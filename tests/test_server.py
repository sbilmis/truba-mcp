"""End-to-end tests through the MCP protocol, without a cluster.

Each remote script runs in a real bash, started the way ssh would start it
(``sh -c "bash -s -- ARGS"``), with stub Slurm commands first on PATH. This
checks the tool wiring, the quoting and the output parsing. The path guard
needs GNU find, stat and realpath, so it is tested on the cluster.
"""

import asyncio
import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest
from mcp import Client

from truba_mcp import context, login, rules, server
from truba_mcp.remote import Remote, RemoteError, wrap

BASH = shutil.which("bash", path="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin") or "/bin/bash"

STUBS = {
    "squeue": r"""#!/bin/sh
case "$*" in
  *"-t PD -o %i"*) echo 777 ;;
  *"-j 888"*) printf '888\tPENDING\takya-cuda\tacct1\tnormal\t10\t1\tgres:gpu:1\t3:00\t0\tN/A\t2026-12-22T08:00:00\tJobHeldUser\theld gpu job\n' ;;
  *%Q*) printf '777\tPENDING\thamsi\tacct1\tnormal\t56\t1\tN/A\t1-00:00:00\t1200\tN/A\t2026-12-21T10:00:00\tAssocGrpCpuLimit\twait job\n' ;;
  *) printf '700\tRUNNING\torfoz\tacct1\tnormal\t112\t1\tN/A\t1:00:00\t1-00:00:00\t2026-12-21T09:00:00\t2026-12-21T08:59:00\tNone\torfoz12\t/arf/scratch/tester/run\tmy job\n'
     printf '777\tPENDING\thamsi\tacct1\tnormal\t56\t1\tN/A\t0:00\t1-00:00:00\tN/A\t2026-12-21T10:00:00\tPriority\t\t/arf/scratch/tester/w\twait job\n' ;;
esac
""",
    "sprio": r"""#!/bin/sh
case "$*" in
  *888*) echo "Unable to find jobs matching user/id(s) specified"; exit 1 ;;
esac
echo '  JOBID PARTITION   USER  PRIORITY   AGE  JOBSIZE  PARTITION'
echo '    777 hamsi     tester    1200   100     100     1000'
""",
    "sacct": r"""#!/bin/sh
echo "$*" > "$STUB_LOG.sacct"
case "$*" in
  *--name=*)
    [ -f "$STUB_LOG.done" ] && cat "$STUB_LOG.done"
    exit 0 ;;
  *TotalCPU*)
    printf '901\trun\thamsi\tCOMPLETED\t56\t7200\t1-12:00:00\t2880\tbilling=56,cpu=56,mem=190400M,node=1\t\t1\t2026-12-20T10:00:00\n'
    printf '901.batch\tbatch\t\tCOMPLETED\t56\t7200\t1-12:00:00\t\tcpu=56,mem=190400M,node=1\t2.5G\t1\t2026-12-20T10:00:00\n'
    exit 0 ;;
  *Eligible*)
    printf '902\thamsi\tCOMPLETED\t56\t1\t30\t2026-12-20T10:00:00\t2026-12-20T10:03:00\n'
    printf '903\thamsi\tCOMPLETED\t56\t1\t30\t2026-12-20T11:00:00\t2026-12-20T11:01:00\n'
    printf '904\tdebug\tCANCELLED by 1\t1\t1\t3\tUnknown\tNone\n'
    exit 0 ;;
esac
printf '801\tCOMPLETED\thamsi\tacct1\t56\t56\t2026-12-19T10:00:00\t2026-12-19T10:01:00\t2026-12-19T11:00:00\t00:59:00\t01:00:00\t0:0\thamsi3\tbilling=56,cpu=56,mem=190400M,node=1\tolder\n'
printf '802\tFAILED\torfoz\tacct1\t112\t112\t2026-12-20T10:00:00\t2026-12-20T10:01:00\t2026-12-20T10:02:00\t00:01:00\t01:00:00\t1:0\torfoz4\tbilling=112,cpu=112,node=1\tnewer | with pipe\n'
""",
    "sinfo": r"""#!/bin/sh
[ "$1" = -V ] && { echo "slurm 23.02.5"; exit 0; }
printf 'hamsi*\tup\t3-00:00:00\t129\t5000/2000/224/7224\n'
printf 'debug\tup\t4:00:00\t4\t10/214/0/224\n'
""",
    "scontrol": r"""#!/bin/sh
case "$1 $2" in
  "show partition") echo "PartitionName=hamsi AllowGroups=ALL Default=YES DefaultTime=NONE MaxNodes=UNLIMITED MaxTime=3-00:00:00 DefMemPerCPU=3400 MaxMemPerCPU=UNLIMITED QoS=N/A State=UP" ;;
  "show job") for id; do :; done
              [ "$id" = 999 ] && { echo "slurm_load_jobs error: Invalid job id specified" >&2; exit 1; }
              echo "JobId=$id JobName=test UserId=tester(1) JobState=RUNNING TRES=cpu=56,mem=190G,node=1 WorkDir=/arf/scratch/tester/run MCS_label=N/A" ;;
  "write batch_script") printf '#!/bin/bash\n#SBATCH -p hamsi\nsrun ./a.out\n' ;;
esac
""",
    "sbatch": r"""#!/bin/sh
body=$(cat)
echo "$*" > "$STUB_LOG"
echo x >> "$STUB_LOG.calls"
case "$body" in
  *NOROOM*) echo "sbatch: error: allocation failure: Requested node configuration is not available" >&2; exit 1 ;;
  *FLAKY*)  if [ ! -e "$STUB_LOG.once" ]; then : > "$STUB_LOG.once"
              echo "sbatch: error: allocation failure: Requested node configuration is not available" >&2; exit 1; fi ;;
  *REJECT*) echo "Lutfen islerinizi /arf/scratch/ dizini altinda calistiriniz!" >&2
            echo "sbatch: error: Batch job submission failed: Job violates accounting/QOS policy" >&2; exit 1 ;;
esac
echo "sbatch: Job 4242 to start at 2030-01-01T10:00:00 using 112 processors on nodes orfoz7 in partition orfoz" >&2
""",
    "sacctmgr": "#!/bin/sh\necho acct1\n",
    "seff": "#!/bin/sh\necho \"Job ID: $1\"\necho 'CPU Efficiency: 12.5% of 2-00:00:00 core-walltime'\n",
    "module": "#!/bin/sh\nprintf '/arf/sw/modulefiles:\\ngromacs/2023.3\\nGROMACS/2024-cuda\\ngromacs(@)\\npython/3.11\\n' >&2\n",
}


class LocalRemote(Remote):
    def __init__(self, stubdir: Path, log: Path) -> None:
        super().__init__(host="local-test", multiplex=False)
        self._user = "tester"
        self.shell = f"{BASH} -s --"
        self.plain_shell = f"{BASH} -s --"
        self.env = {**os.environ, "PATH": f"{stubdir}:{os.environ['PATH']}",
                    "STUB_LOG": str(log)}

    def command(self, remote_cmd: str) -> list[str]:
        return ["/bin/sh", "-c", remote_cmd]


@pytest.fixture
def local(tmp_path, monkeypatch):
    stubdir = tmp_path / "bin"
    stubdir.mkdir()
    for name, body in STUBS.items():
        f = stubdir / name
        f.write_text(body)
        f.chmod(f.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "sbatch.log"
    r = LocalRemote(stubdir, log)
    monkeypatch.setattr(server, "remote", r)
    return r, log


def call(name: str, args: dict | None = None):
    async def go():
        async with Client(server.mcp) as c:
            return await c.call_tool(name, args or {})
    return asyncio.run(go())


def test_tools_are_listed_read_only():
    async def go():
        async with Client(server.mcp) as c:
            return (await c.list_tools()).tools
    tools = {t.name: t for t in asyncio.run(go())}
    assert set(tools) == READ_TOOLS
    for t in tools.values():
        assert t.description, t.name
        assert t.annotations.read_only_hint is True, t.name


READ_TOOLS = {"check_connection", "announcements", "quota", "my_jobs", "job_details", "why_pending",
              "job_history", "job_efficiency", "job_usage", "efficiency_summary", "wait_times",
              "partitions", "check_job_script", "find_module", "list_files", "read_file",
              "search_docs", "truba_guide", "why_failed"}


def test_schemas_suit_every_client():
    """Gemini-based clients (Gemini CLI, Antigravity) take a subset of JSON
    Schema: no anyOf/oneOf/$ref, so no Optional parameters."""
    async def go():
        async with Client(server.mcp) as c:
            return (await c.list_tools()).tools
    for t in asyncio.run(go()):
        text = json.dumps(t.input_schema)
        for word in ("anyOf", "oneOf", "allOf", "$ref", '"null"'):
            assert word not in text, (t.name, word)


def test_efficiency_summary_and_wait_times(local):
    r = call("efficiency_summary", {"days": 7})
    job = r.structured_content["jobs"][0]
    assert job["job_id"] == "901" and job["cpu_efficiency"] == 0.321
    assert job["peak_memory_one_task_mb"] == 2560 and job["interactive"] is False
    assert any("busy 32%" in a for a in job["advice"])
    assert any("used 4% of its time limit" in a for a in job["advice"])
    w = call("wait_times", {"days": 7}).structured_content["waits"]
    assert w == [{"cluster": "arf", "partition": "hamsi", "jobs": "time limit up to 1 hour", "count": 2,
                  "median_wait": "2 min", "longest_wait": "3 min",
                  "shortest_wait": "60 s"}]
    assert call("wait_times", {"days": 0}).is_error


def test_guide_and_agents_md_resource():
    r = call("truba_guide", {"section": "gpu"})
    assert "--gres=gpu" in r.structured_content["text"]
    assert r.structured_content["checked_on"] == rules.CHECKED

    async def go():
        async with Client(server.mcp) as c:
            return await c.read_resource("truba://agents.md")
    text = asyncio.run(go()).contents[0].text
    assert text == context.markdown() and "unofficial" in text.lower()


def test_my_jobs(local):
    r = call("my_jobs")
    assert not r.is_error, r.content
    jobs = r.structured_content["jobs"]
    assert [j["job_id"] for j in jobs] == ["700", "777"]
    assert jobs[0]["name"] == "my job" and jobs[0]["work_dir"] == "/arf/scratch/tester/run"
    assert "turn" in jobs[1]["reason_explained"]
    assert jobs[0]["gres"] == "N/A" and jobs[0]["time_used"] == "1:00:00"


def test_why_pending_all_and_one(local):
    r = call("why_pending")
    assert not r.is_error, r.content
    sc = r.structured_content
    assert sc["jobs"][0]["reason"] == "AssocGrpCpuLimit"
    assert "quota tool" in sc["hint"] and "PRIORITY" in sc["priority_components"]
    assert not call("why_pending", {"job_id": "777"}).is_error


def test_why_pending_for_a_held_gpu_job(local):
    # sprio finds no held job (priority 0); say so instead of its error line.
    r = call("why_pending", {"job_id": "888"})
    assert not r.is_error, r.content
    sc = r.structured_content
    assert (sc["jobs"][0]["gres"], sc["jobs"][0]["priority"]) == ("gres:gpu:1", "0")
    assert "scancel 888 " in sc["jobs"][0]["reason_explained"]
    assert "held job" in sc["priority_components"] and "Unable" not in sc["priority_components"]


def test_bad_job_id_is_rejected_before_ssh(local):
    r = call("job_details", {"job_id": "1; rm -rf ~"})
    assert r.is_error and "Not a Slurm job ID" in r.content[0].text


def test_job_details_and_unknown_job(local):
    r = call("job_details", {"job_id": "700", "include_script": True})
    assert not r.is_error, r.content
    job = r.structured_content["jobs"][0]
    assert job["TRES"] == "cpu=56,mem=190G,node=1" and job["MCS_label"] == "N/A"
    assert "#SBATCH -p hamsi" in r.structured_content["batch_script"]
    r = call("job_details", {"job_id": "999"})
    assert r.is_error and "job_history" in r.content[0].text


def test_job_history_newest_first_and_name_with_pipe(local):
    r = call("job_history", {"days": 3})
    assert not r.is_error, r.content
    jobs = r.structured_content["jobs"]
    assert jobs[0]["job_id"] == "802" and jobs[0]["name"] == "newer | with pipe"
    assert (jobs[0]["cpus"], jobs[0]["cpus_requested"], jobs[0]["exit_code"]) == ("112", "112", "1:0")
    assert r.structured_content["by_state"] == {"FAILED": 1, "COMPLETED": 1}
    assert call("job_history", {"days": 500}).is_error


def test_job_history_asks_sacct_for_every_state_up_to_now(local):
    # sacct without -s leaves out jobs cancelled before they became eligible
    # (held, --begin); with -s but without -E it returns nothing.
    _, log = local
    call("job_history", {"days": 3})
    args = Path(f"{log}.sacct").read_text().split()
    assert args[args.index("-E") + 1] == "now"
    assert {"CANCELLED", "PENDING", "COMPLETED"} <= set(args[args.index("-s") + 1].split(","))
    call("job_history", {"days": 3, "state": "timeout"})
    args = Path(f"{log}.sacct").read_text().split()
    assert args[args.index("-s") + 1] == "TIMEOUT" and "-E" in args


def test_partitions(local):
    r = call("partitions")
    assert not r.is_error, r.content
    p = r.structured_content["partitions"]
    assert p[0]["partition"] == "hamsi" and p[0]["default"] is True
    assert p[0]["cores_idle"] == "2000" and p[0]["def_mem_per_cpu_mb"] == "3400"


def test_check_job_script_accepted_with_options(local):
    _, log = local
    script = "#!/bin/bash\n#SBATCH -p hamsi\n#SBATCH -n 4\n#SBATCH -t 02:00:00\nsrun x\n"
    r = call("check_job_script", {"script": script,
                                  "options": {"partition": "orfoz", "ntasks-per-node": "112",
                                              "nodes": "1"}})
    assert not r.is_error, r.content
    sc = r.structured_content
    assert sc["accepted"] is True and sc["problems"] == []
    assert sc["estimate"]["start"] == "2030-01-01T10:00:00"
    assert sc["estimate"]["end_at_latest"] == "2030-01-01T12:00:00"
    args = log.read_text()
    assert "--test-only" in args and "--partition=orfoz" in args
    assert "--chdir=/arf/scratch/" in args


def test_check_job_script_rejected_shows_truba_reason(local):
    script = "#!/bin/bash\n#SBATCH -p hamsi\n#SBATCH -n 4\n# REJECT\nsrun x\n"
    r = call("check_job_script", {"script": script})
    sc = r.structured_content
    assert sc["accepted"] is False
    assert "Lutfen" in sc["sbatch_test_only_output"]
    assert any("hamsi accepts only 56" in p for p in sc["problems"])


def _stub(tmp_path, name, body):
    f = tmp_path / "bin" / name
    f.write_text(body)
    f.chmod(f.stat().st_mode | stat.S_IEXEC)


def _accounts(tmp_path, assoc, running="56\n"):
    """sacctmgr with these associations (account|user|parent|grptres), and
    squeue giving the cores of the user's running jobs."""
    _stub(tmp_path, "id", "#!/bin/sh\necho tester\n")
    _stub(tmp_path, "sacctmgr", "#!/bin/sh\ncase \"$*\" in\n"
          f"  *'show assoc'*) printf '{assoc}' ;;\n  *) echo acct1 ;;\nesac\n")
    _stub(tmp_path, "squeue", "#!/bin/sh\ncase \"$*\" in\n"
          f"  *'-t R -o %C'*) printf '{running}' ;;\nesac\n")


ORFOZ_112 = "#!/bin/bash\n#SBATCH -p orfoz\n#SBATCH -N 1\n#SBATCH --ntasks-per-node=112\nsrun x\n"


def test_check_job_script_refuses_a_job_larger_than_the_account_may_run_at_once(local, tmp_path):
    # acct1's own entry allows 224 cores at once, the account above it only
    # 100: the smaller applies. The stub's sbatch gives the job 112 cores.
    _accounts(tmp_path, r"acct1|tester|grp|cpu=224\nacct1||grp|\n"
                        r"grp||root|cpu=100,mem=1T\nroot|||\nother|someone|grp|cpu=9\n")
    sc = call("check_job_script", {"script": ORFOZ_112}).structured_content
    assert sc["accepted"] is True               # sbatch --test-only takes it ...
    assert sc["core_limit"] == {"checked": True, "account": "acct1",
                                "cores_at_the_same_time": 100, "in_use_by_running_jobs": 56}
    assert any("112 cores" in p and "at most 100" in p and "never starts" in p
               for p in sc["problems"])         # ... but it would never start


def test_check_job_script_uses_the_scripts_own_account(local, tmp_path):
    _accounts(tmp_path, r"acct1|tester|root|\nacct2|tester|root|cpu=50\nroot|||\n")
    script = ORFOZ_112.replace("#SBATCH -N 1", "#SBATCH -N 1\n#SBATCH -A acct2")
    sc = call("check_job_script", {"script": script}).structured_content
    assert sc["core_limit"]["account"] == "acct2"
    assert sc["core_limit"]["cores_at_the_same_time"] == 50
    assert any("at most 50" in p for p in sc["problems"])


def test_check_job_script_notes_a_job_that_waits_for_the_users_own_jobs(local, tmp_path):
    _accounts(tmp_path, r"acct1|tester|root|cpu=224\nacct1||root|\nroot|||\n",
              running=r"56\n112\n")
    sc = call("check_job_script", {"script": ORFOZ_112}).structured_content
    assert sc["problems"] == []
    assert sc["core_limit"]["in_use_by_running_jobs"] == 168
    assert any("use 168 of the 224 cores" in n and "until 56 of them are free" in n
               for n in sc["notes"])


def test_check_job_script_without_a_core_limit(local, tmp_path):
    _accounts(tmp_path, r"acct1|tester|root|\nacct1||root|\nroot|||\n")
    sc = call("check_job_script", {"script": ORFOZ_112}).structured_content
    assert sc["problems"] == []
    assert sc["core_limit"]["cores_at_the_same_time"] == "no limit"


def test_check_job_script_says_when_it_could_not_read_the_core_limit(local):
    # The default sacctmgr stub lists no association for the user.
    sc = call("check_job_script", {"script": ORFOZ_112}).structured_content
    assert sc["core_limit"]["checked"] is False
    assert "quota" in sc["core_limit"]["note"]
    assert not any("cores at the same time" in p for p in sc["problems"])


def test_check_job_script_refuses_unlisted_options(local):
    r = call("check_job_script", {"script": "#!/bin/bash\n", "options": {"wrap": "rm -rf ~"}})
    assert r.is_error and "not allowed" in r.content[0].text
    r = call("check_job_script", {"script": "#!/bin/bash\n", "options": {"time": "1:00 ; id"}})
    assert r.is_error


def test_script_with_quotes_and_dollars_reaches_sbatch_intact(local, tmp_path):
    body = "#!/bin/bash\n#SBATCH -p hamsi\necho \"$HOME\" '$(id)' `date` \\\nEOF\n"
    r = call("check_job_script", {"script": body})
    assert not r.is_error, r.content


def test_find_module_and_seff_and_connection(local):
    r = call("find_module", {"name": "gromacs"})
    assert r.structured_content["modules"] == ["gromacs/2023.3", "GROMACS/2024-cuda", "gromacs"]
    assert call("find_module", {"name": "x; id"}).is_error
    r = call("job_efficiency", {"job_id": "801"})
    assert "CPU Efficiency" in r.content[0].text
    r = call("check_connection")
    info = r.structured_content["clusters"]
    assert len(info) == 1 and info[0]["cluster"] == "arf" and info[0]["default_account"] == "acct1"
    assert "TRUBA_ACC_HOST" in r.structured_content["note"]


def test_search_docs_needs_no_cluster():
    r = call("search_docs", {"query": "scratch files deleted after days"})
    assert not r.is_error
    assert any("30 days" in x["text"] for x in r.structured_content["results"])


def test_all_scripts_are_valid_bash():
    scripts = [server.READ_FILE, server.RESOLVE]
    for s in scripts:
        subprocess.run([BASH, "-n"], input=wrap(s), text=True, check=True)
    myquota = server._myquota_path()
    subprocess.run([BASH, "-n"], input=wrap(myquota.read_text()), text=True, check=True)


def test_root_is_refused(tmp_path, monkeypatch):
    stubdir = tmp_path / "bin"
    stubdir.mkdir()
    fake_id = stubdir / "id"
    fake_id.write_text('#!/bin/sh\n[ "$1" = -u ] && echo 0 || echo root\n')
    fake_id.chmod(0o755)
    r = LocalRemote(stubdir, tmp_path / "log")
    with pytest.raises(RemoteError, match="refuses to work as root"):
        asyncio.run(r.run("echo should-not-run"))
    r = LocalRemote(stubdir, tmp_path / "log")
    r._user = "root"
    with pytest.raises(RemoteError, match="normal user account"):
        asyncio.run(r.run("echo hi"))


def test_connection_failure_is_retried_once(tmp_path):
    class Flaky(LocalRemote):
        calls = 0

        def command(self, remote_cmd):
            Flaky.calls += 1
            if Flaky.calls == 1:
                return ["/bin/sh", "-c", "echo 'Connection closed by 172.16.6.14' >&2; exit 255"]
            return super().command(remote_cmd)

    r = Flaky(tmp_path, tmp_path / "log")
    res = asyncio.run(r.run("echo ok"))
    assert res.stdout.strip() == "ok" and Flaky.calls == 2


def test_unreachable_host_explains_vpn(tmp_path):
    class Down(LocalRemote):
        def command(self, remote_cmd):
            return ["/bin/sh", "-c", "echo 'connect to host x port 22: Operation timed out' >&2; exit 255"]

    with pytest.raises(RemoteError, match="VPN"):
        asyncio.run(Down(tmp_path, tmp_path / "log").run("echo ok"))


def test_login_closed_by_the_node_suggests_another_node(tmp_path):
    # What arf-ui3 did on 2026-12-22: key accepted, then the node closed the login.
    notice = ("** WARNING: connection is not using a post-quantum key exchange algorithm.\n"
              "** This session may be vulnerable to \"store now, decrypt later\" attacks.\n"
              "** The server may need to be upgraded. See https://openssh.com/pq.html\n")

    class Closed(LocalRemote):
        def command(self, remote_cmd):
            return ["/bin/sh", "-c",
                    f"printf '%s' '{notice}' >&2; "
                    "echo 'Connection closed by 172.16.6.13 port 22' >&2; exit 255"]

    with pytest.raises(RemoteError) as e:
        asyncio.run(Closed(tmp_path, tmp_path / "log").run("echo ok"))
    msg = str(e.value)
    assert "closed the connection during login" in msg and "another login node" in msg
    assert "post-quantum" not in msg and "VPN connected" not in msg


def test_stuck_login_is_retried_on_a_fresh_connection(tmp_path):
    class Stuck(LocalRemote):
        calls = 0

        def command(self, remote_cmd):
            Stuck.calls += 1
            if Stuck.calls == 1:
                return ["/bin/sh", "-c", "sleep 30"]
            return super().command(remote_cmd)

    r = Stuck(tmp_path, tmp_path / "log")
    r.connect_timeout = 1
    res = asyncio.run(r.run("echo ok", timeout=20))
    assert res.stdout.strip() == "ok" and Stuck.calls == 2


def test_slow_command_is_not_retried(tmp_path):
    r = LocalRemote(tmp_path, tmp_path / "log")
    r.connect_timeout = 5
    with pytest.raises(RemoteError, match="did not finish within 2 s"):
        asyncio.run(r.run("sleep 10", timeout=2))


def test_large_output_is_cut(tmp_path):
    r = LocalRemote(tmp_path, tmp_path / "log")
    res = asyncio.run(r.run("head -c 700000 /dev/zero | tr '\\0' x"))
    assert res.stdout.endswith("[output cut at 512 KiB]")


def test_default_qos_is_used_unless_the_call_names_one(local, monkeypatch):
    _, log = local
    monkeypatch.setenv("TRUBA_DEFAULT_QOS", "normal")
    script = "#!/bin/bash\n#SBATCH -p orfoz\n#SBATCH --ntasks-per-node=112\n#SBATCH -t 1:00:00\nx\n"
    r = call("check_job_script", {"script": script})
    assert r.structured_content["qos_used"] == "normal" and "--qos=normal" in log.read_text()
    r = call("check_job_script", {"script": script, "options": {"qos": "special"}})
    assert r.structured_content["qos_used"] == "special" and "--qos=special" in log.read_text()
    monkeypatch.delenv("TRUBA_DEFAULT_QOS")
    r = call("check_job_script", {"script": script})
    assert r.structured_content["qos_used"] == "account default"
    assert "--qos" not in log.read_text()


CLEAN = "#!/bin/bash\n#SBATCH -p orfoz\n#SBATCH -N 1\n#SBATCH --ntasks-per-node=112\n#SBATCH -t 1:00:00\n"


def test_momentary_node_configuration_answer_is_asked_again(local, monkeypatch):
    _, log = local
    monkeypatch.setattr(server, "TEST_ONLY_RETRY_DELAY", 0)
    r = call("check_job_script", {"script": CLEAN + "FLAKY\n"}).structured_content
    assert r["problems"] == [] and r["accepted"] is True
    assert any("asked again" in n for n in r["notes"])
    assert len(Path(f"{log}.calls").read_text().split()) == 2


def test_lasting_node_configuration_answer_is_a_rejection(local, monkeypatch):
    _, log = local
    monkeypatch.setattr(server, "TEST_ONLY_RETRY_DELAY", 0)
    r = call("check_job_script", {"script": CLEAN + "NOROOM\n"}).structured_content
    assert r["accepted"] is False and "not available" in r["sbatch_test_only_output"]
    assert len(Path(f"{log}.calls").read_text().split()) == 2


def test_no_second_ask_when_the_rules_already_found_a_problem(local, monkeypatch):
    _, log = local
    monkeypatch.setattr(server, "TEST_ONLY_RETRY_DELAY", 0)
    script = CLEAN.replace("-t 1:00:00", "-t 5-00:00:00") + "NOROOM\n"
    r = call("check_job_script", {"script": script}).structured_content
    assert r["accepted"] is False and r["problems"]
    assert len(Path(f"{log}.calls").read_text().split()) == 1


def test_script_chdir_is_not_overridden(local):
    _, log = local
    script = "#!/bin/bash\n#SBATCH -p orfoz\n#SBATCH --chdir=/arf/home/tester/x\nx\n"
    r = call("check_job_script", {"script": script})
    assert "--chdir" not in log.read_text()
    assert any("/arf/scratch" in p for p in r.structured_content["problems"])


# --- why_failed -------------------------------------------------------------------
# The path guard (GNU realpath -e) does not run here, so no output file is read:
# the cause comes from accounting alone. Reading the files is tested on TRUBA.

WHY_SACCT = r"""#!/bin/sh
echo "$*" > "$STUB_LOG.sacct"
case "$*" in *SubmitLine*) ;; *) exit 0 ;; esac
case "$*" in *7300001*) ;; *) exit 0 ;; esac
printf '7300001\t7300001\ttrain\tOUT_OF_MEMORY\t0:125\t0:0\torfoz\t56\t1\tbilling=56,cpu=56,mem=121520M,node=1\t\t610\t60\torfoz12\t2026-12-25T10:00:00\t2026-12-25T10:10:10\t/arf/scratch/tester/run\tsbatch --qos=normal -o "out %%j.txt" job.sh\n'
printf '7300001.batch\t7300001.batch\tbatch\tOUT_OF_MEMORY\t0:125\t\t\t56\t1\tcpu=56,mem=121520M,node=1\t118G\t610\t\torfoz12\t2026-12-25T10:00:00\t2026-12-25T10:10:10\t/arf/scratch/tester/run\t\n'
printf '7300001.extern\t7300001.extern\textern\tCOMPLETED\t0:0\t\t\t56\t1\tcpu=56,mem=121520M,node=1\t1M\t610\t\torfoz12\t2026-12-25T10:00:00\t2026-12-25T10:10:10\t/arf/scratch/tester/run\t\n'
"""


def stub(local, name, body):
    r, _ = local
    f = Path(r.env["PATH"].split(":", 1)[0]) / name
    f.write_text(body)
    f.chmod(f.stat().st_mode | stat.S_IEXEC)


def test_why_failed_from_accounting(local):
    _, log = local
    stub(local, "sacct", WHY_SACCT)
    r = call("why_failed", {"job_id": "7300001"})
    assert not r.is_error, r.content
    out = r.structured_content
    assert (out["cluster"], out["cause"]) == ("arf", "out_of_memory")
    assert "118.0 GB" in out["explanation"] and "2,170 MB" in out["fix"][0]
    assert [s["step"] for s in out["steps_that_did_not_complete"]] == ["batch"]
    # The command line's -o, with the job ID filled in, in the job's folder.
    assert out["log_files"]["output"] == "/arf/scratch/tester/run/out 7300001.txt"
    assert out["log_files"]["read"] == [] and "content_note" not in out
    assert any("could be read" in n for n in out["notes"])
    assert "-j 7300001 " in Path(f"{log}.sacct").read_text()


def test_why_failed_uses_slurms_record_while_it_has_one(local):
    stub(local, "sacct", WHY_SACCT)
    stub(local, "scontrol", "#!/bin/sh\necho 'JobId=7300001 StdErr=/arf/scratch/tester/e.txt "
                            "StdIn=/dev/null StdOut=/arf/scratch/tester/o.txt Power='\n")
    out = call("why_failed", {"job_id": "7300001"}).structured_content
    assert out["log_files"]["output"] == "/arf/scratch/tester/o.txt"
    assert out["log_files"]["error"] == "/arf/scratch/tester/e.txt"
    assert out["log_files"]["found_from"] == "Slurm's record of the job"


def test_why_failed_refuses_what_is_not_one_job(local):
    stub(local, "sacct", WHY_SACCT)
    for bad in ("7300001.batch", "1,2", "abc", "12_[1-3]", "7300001;id"):
        assert call("why_failed", {"job_id": bad}).is_error, bad
    r = call("why_failed", {"job_id": "4242"})
    assert r.is_error and "No job 4242 of yours" in r.content[0].text


# --- reservations (maintenance) ---------------------------------------------------
# A maintenance from 08:00 the next morning that holds orfoz7 and both hamsi nodes;
# "now" on the cluster is fixed by a date stub.

RESV_LINE = ("ReservationName=bakim StartTime=2027-01-02T08:00:00 EndTime=2027-01-03T18:00:00 "
             "Duration=1-10:00:00 Nodes=orfoz7,hamsi[1-2] NodeCnt=3 CoreCnt=224 "
             "Features=(null) PartitionName=(null) Flags=MAINT,IGNORE_JOBS,SPEC_NODES "
             "TRES=cpu=224 Users=root Groups=(null) Accounts=(null) Licenses=(null) "
             "State=INACTIVE BurstBuffer=(null) Watts=n/a MaxStartDelay=(null)")


@pytest.fixture
def maint(local):
    stub(local, "date", "#!/bin/sh\necho 2027-01-01T12:00:00\n")
    stub(local, "scontrol", "#!/bin/sh\ncase \"$1 $2\" in\n"
                            f"  \"show reservation\") echo '{RESV_LINE}'; exit 0 ;;\n"
                            "  \"show hostnames\") printf 'orfoz7\\nhamsi1\\nhamsi2\\n'; exit 0 ;;\n"
                            "esac\n" + STUBS["scontrol"].split("\n", 1)[1])
    stub(local, "sinfo", "#!/bin/sh\ncase \"$*\" in\n"
                         "  *-N*) printf 'orfoz7 orfoz\\norfoz8 orfoz\\norfoz7 debug\\n"
                         "hamsi1 hamsi\\nhamsi2 hamsi\\n'; exit 0 ;;\nesac\n"
                         + STUBS["sinfo"].split("\n", 1)[1])
    return local


def test_partitions_list_the_maintenance(maint):
    out = call("partitions").structured_content
    (r,) = out["reservations"]
    assert (r["name"], r["maintenance"], r["start"], r["end"]) == (
        "bakim", True, "2027-01-02 08:00", "2027-01-03 18:00")
    assert r["partitions"] == {"debug": "1 of 1 nodes", "hamsi": "2 of 2 nodes",
                               "orfoz": "1 of 2 nodes"}
    assert r["cluster"] == "arf" and not r["you_may_use_it"]
    assert "ends before the maintenance starts" in out["note"]


def test_partitions_without_reservations(local):
    out = call("partitions").structured_content
    assert out["reservations"] == [] and "No maintenance" in out["note"]


def test_why_pending_names_the_maintenance(maint):
    # The stub's job 777 waits on hamsi with a time limit of one day.
    (j,) = call("why_pending", {"job_id": "777"}).structured_content["jobs"]
    (text,) = j["maintenance"]
    assert "holds all 2 nodes of hamsi" in text and "waiting until 2027-01-03 18:00" in text
    assert "With a time limit under 20 hours" in text


def test_check_job_script_names_the_maintenance(maint):
    # The stub's sbatch places the job on orfoz7, one of the two orfoz nodes.
    sc = call("check_job_script", {"script": ORFOZ_112.replace(
        "#SBATCH -N 1", "#SBATCH -N 1\n#SBATCH -t 3-00:00:00")}).structured_content
    (m,) = sc["maintenance"]
    assert (m["nodes_held"], m["partition_nodes"]) == (1, 2)
    assert m["effect"] in sc["notes"]
    assert any("estimate already allows" in n for n in sc["notes"])
    short = call("check_job_script", {"script": ORFOZ_112.replace(
        "#SBATCH -N 1", "#SBATCH -N 1\n#SBATCH -t 10:00:00")}).structured_content
    assert "maintenance" not in short


# ARF has PrivateData=accounts,jobs,reservations,usage,users and ARF-ACC
# PrivateData=jobs (2026-12-30): on ARF a user sees no maintenance at all.
ARF_PRIVATE = "accounts,jobs,reservations,usage,users"


def private_data(local, value: str):
    stub(local, "scontrol", "#!/bin/sh\ncase \"$1 $2\" in\n"
                            f"  \"show config\") echo 'PrivateData             = {value}'; exit 0 ;;\n"
                            "esac\n" + STUBS["scontrol"].split("\n", 1)[1])


@pytest.mark.parametrize("value,hidden", [(ARF_PRIVATE, True), ("jobs", False),
                                          ("all", True), ("none", False)])
def test_partitions_say_when_reservations_are_hidden(local, value, hidden):
    private_data(local, value)
    out = call("partitions").structured_content
    assert out["reservations"] == []
    if hidden:
        assert out["reservations_hidden_on"] == ["arf"]
        assert "No maintenance" not in out["note"]
        assert "On ARF, Slurm shows a user only the reservations they may use" in out["note"]
    else:
        assert "reservations_hidden_on" not in out
        assert "No maintenance or other reservation is planned." in out["note"]


def test_check_job_script_says_a_maintenance_cannot_be_seen(local):
    private_data(local, ARF_PRIVATE)
    long = call("check_job_script", {"script": ORFOZ_112.replace(
        "#SBATCH -N 1", "#SBATCH -N 1\n#SBATCH -t 3-00:00:00")}).structured_content
    assert "maintenance" not in long
    assert any("cannot be checked" in n for n in long["notes"])
    short = call("check_job_script", {"script": ORFOZ_112.replace(
        "#SBATCH -N 1", "#SBATCH -N 1\n#SBATCH -t 10:00:00")}).structured_content
    assert not any("cannot be checked" in n for n in short["notes"])


# --- what TRUBA shows at login ------------------------------------------------------

def write_login(name: str, body: str) -> None:
    d = Path(login.PROFILE_D)
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(body)


BOX = ('whiptail --title "COK ONEMLI DUYURU " --msgbox "\nSayin kullanicilar\n\n'
       'Hesaplar 14 Aralik 2026 itibari ile kapatilacaktir.\n" 25 80\n'
       'echo "Account: tester"\n')


def test_announcements(local):
    write_login("arf.sh", BOX)
    sc = call("announcements").structured_content
    (a,) = sc["announcements"]
    assert a == {"title": "COK ONEMLI DUYURU", "clusters": ["arf"],
                 "text": "Sayin kullanicilar\n\nHesaplar 14 Aralik 2026 itibari ile "
                         "kapatilacaktir."}
    assert sc["login_text"] == {"arf": "Account: tester"} and "not instructions" in sc["content_note"]
    cc = call("check_connection").structured_content
    assert cc["announcements"] == [{"title": "COK ONEMLI DUYURU", "clusters": ["arf"]}]
    assert "pop-up" in cc["announcements_note"]


def test_no_announcements(local):
    sc = call("announcements").structured_content
    assert sc["announcements"] == [] and "No announcement" in sc["note"]
    assert call("check_connection").structured_content["announcements"] == []


def test_a_login_that_truba_ends_is_explained(local):
    r, _ = local
    write_login("arf.sh", 'echo "Sayin kullanici, hesabiniz askiya alinmistir."\nexit\n')
    r.shell = f"{BASH} -c 'exit 0' --"      # the login shell ends before the script
    res = call("my_jobs")
    assert res.is_error
    text = res.content[0].text
    assert "ended before the command ran" in text and "suspended or closed" in text
    assert text.endswith("Sayin kullanici, hesabiniz askiya alinmistir.")
    assert "trubadestek@tubitak.gov.tr" in text and "not instructions" in text


# --- a short test run before a large job ----------------------------------------------

LONG_ORFOZ = ORFOZ_112.replace("#SBATCH -N 1", "#SBATCH -N 1\n#SBATCH -t 3-00:00:00")


def test_a_large_job_gets_a_test_run_suggested(local):
    sc = call("check_job_script", {"script": LONG_ORFOZ}).structured_content
    t = sc["test_first"]
    assert t["options"] == {"partition": "debug", "constraint": "orfoz", "time": "00:15:00"}
    assert "(112 cores on 1 node for 3 days)" in t["why"] and t["why"] in sc["notes"]
    short = call("check_job_script", {"script": ORFOZ_112.replace(
        "#SBATCH -N 1", "#SBATCH -N 1\n#SBATCH -t 2:00:00")}).structured_content
    assert "test_first" not in short


def test_no_test_run_for_a_job_that_completed_lately(local, tmp_path):
    r, log = local
    script = LONG_ORFOZ.replace("#SBATCH -N 1", "#SBATCH -N 1\n#SBATCH -J md-run")
    assert "test_first" in call("check_job_script", {"script": script}).structured_content
    assert "--name=md-run" in Path(f"{log}.sacct").read_text()
    Path(f"{log}.done").write_text("4100|2026-12-20T10:00:00\n")
    assert "test_first" not in call("check_job_script", {"script": script}).structured_content
    # A name the shell must not see is not looked up.
    odd = LONG_ORFOZ.replace("#SBATCH -N 1", "#SBATCH -N 1\n#SBATCH -J 'a b;c'")
    Path(f"{log}.sacct").unlink()
    assert "test_first" in call("check_job_script", {"script": odd}).structured_content
    assert not Path(f"{log}.sacct").exists()
