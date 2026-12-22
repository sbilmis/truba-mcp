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

from truba_mcp import context, rules, server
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


READ_TOOLS = {"check_connection", "quota", "my_jobs", "job_details", "why_pending",
              "job_history", "job_efficiency", "job_usage", "efficiency_summary", "wait_times",
              "partitions", "check_job_script", "find_module", "list_files", "read_file",
              "search_docs", "truba_guide"}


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
