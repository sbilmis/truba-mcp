"""The opt-in submit_job, cancel_job and submit_limits tools, offline.

The remote scripts run locally against stub Slurm commands; a temporary folder
stands in for /arf/scratch.
"""

import asyncio
import json
import stat

import pytest
from mcp import Client

from test_server import STUBS, LocalRemote, call
from truba_mcp import server, submit

GOOD = """#!/bin/bash
#SBATCH -p orfoz
#SBATCH -N 1
#SBATCH --ntasks-per-node=112
#SBATCH -t 00:10:00
srun ./a.out
"""

EXTRA_STUBS = {
    "id": "#!/bin/sh\necho tester\n",
    "scancel": '#!/bin/sh\necho "$*" >> "$STUB_LOG.scancel"\n',
}
SBATCH = r"""#!/bin/sh
for a; do last=$a; done
case "$*" in
  *--parsable*)
    body=$(cat)
    [ -z "$body" ] && [ -f "$last" ] && body=$(cat "$last")
    echo "$* | $(pwd)" >> "$STUB_LOG.submit"
    printf '%s\n' "$body" > "$STUB_LOG.body"
    echo 4243; exit 0 ;;
esac
""" + STUBS["sbatch"].split("\n", 1)[1]
SQUEUE = r"""#!/bin/sh
case "$*" in
  *"%u|%T"*) case "$*" in
               *4243*) echo "tester|PENDING|orfoz|mcp" ;;
               *5000*) echo "other|RUNNING|hamsi|theirs" ;;
               *777*) echo "tester|PENDING|hamsi|wait job" ;;
             esac; exit 0 ;;
  *"-o %T"*) exit 0 ;;
  *"-o %i"*) echo 700; echo 777; exit 0 ;;
esac
""" + STUBS["squeue"].split("\n", 1)[1]


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    stubdir = tmp_path / "bin"
    stubdir.mkdir()
    for name, body in {**STUBS, **EXTRA_STUBS, "sbatch": SBATCH, "squeue": SQUEUE}.items():
        f = stubdir / name
        f.write_text(body)
        f.chmod(f.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "stub.log"
    monkeypatch.setattr(server, "remote", LocalRemote(stubdir, log))
    fake = tmp_path / "fs"
    (fake / "arf/scratch/tester").mkdir(parents=True)
    monkeypatch.setattr(server, "SUBMIT", server.SUBMIT
                        .replace("root=/arf/scratch/", f"root={fake}/arf/scratch/")
                        .replace("wd=$1;", f"wd={fake}$1;"))
    monkeypatch.setenv("TRUBA_MCP_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(server, "_session_submits", 0)
    server.enable_submit_tools()
    yield tmp_path, log, fake
    server.disable_submit_tools()


def settings(tmp_path, read=True, **kw):
    """Write the settings file; read=True stands for a new session, which reads
    it when the server starts."""
    lines = ["[submit]"] + [f"{k} = {json.dumps(v)}" for k, v in kw.items()]
    (tmp_path / "config.toml").write_text("\n".join(lines) + "\n")
    if read:
        server.read_limits()


def test_tools_appear_only_when_turned_on(cluster):
    async def go():
        async with Client(server.mcp) as c:
            return {t.name: t for t in (await c.list_tools()).tools}
    tools = asyncio.run(go())
    assert tools["submit_job"].annotations.read_only_hint is False
    assert tools["cancel_job"].annotations.destructive_hint is True
    assert tools["submit_limits"].annotations.read_only_hint is True
    server.disable_submit_tools()
    assert not {"submit_job", "cancel_job", "submit_limits"} & set(asyncio.run(go()))


def test_default_limits_allow_only_small_debug_jobs(cluster):
    r = call("submit_job", {"script": GOOD}).structured_content
    assert r["submitted"] is False
    assert any("orfoz is not in the allowed" in x for x in r["over_limits"])
    assert any("112 cores; at most 56" in x for x in r["over_limits"])
    tmp_path, log, _ = cluster
    assert not (tmp_path / "stub.log.submit").exists()


def test_submit_saves_the_script_and_logs_it(cluster):
    tmp_path, log, fake = cluster
    settings(tmp_path, partitions=["orfoz"], max_cores=112, max_time="01:00:00")
    r = call("submit_job", {"script": GOOD, "workdir": "/arf/scratch/tester/run1"})
    assert not r.is_error, r.content
    out = r.structured_content
    assert out["submitted"] is True and out["job_id"] == "4243"
    assert out["request"] == {"partition": "orfoz", "nodes": 1, "cores": 112, "gpus": 0,
                              "time": "00:10:00", "qos": "normal", "jobs": 1}
    saved = list((fake / "arf/scratch/tester/run1").glob("truba-mcp-*.sh"))
    assert len(saved) == 1 and saved[0].read_text() == GOOD
    args = (tmp_path / "stub.log.submit").read_text()
    assert "--qos=normal" in args and str(fake / "arf/scratch/tester/run1") in args
    entry = submit.read_log()[-1]
    assert entry["action"] == "submit" and entry["job_id"] == "4243"
    assert entry["host"] == "local-test" and len(entry["script_sha256"]) == 64


def test_session_limit(cluster):
    tmp_path, _, _ = cluster
    settings(tmp_path, partitions=["orfoz"], max_cores=112, max_time="01:00:00",
             max_jobs_per_session=1)
    assert call("submit_job", {"script": GOOD}).structured_content["submitted"]
    r = call("submit_job", {"script": GOOD}).structured_content
    assert not r["submitted"] and any("0 of 1 left" in x for x in r["over_limits"])


def test_arrays_count_as_many_jobs(cluster):
    tmp_path, _, _ = cluster
    settings(tmp_path, partitions=["orfoz"], max_cores=112, max_time="01:00:00")
    script = GOOD.replace("#SBATCH -t", "#SBATCH --array=0-9\n#SBATCH -t")
    r = call("submit_job", {"script": script}).structured_content
    assert not r["submitted"] and any("10 job(s)" in x for x in r["over_limits"])


def test_problems_and_warnings_stop_the_submit(cluster):
    tmp_path, _, _ = cluster
    settings(tmp_path, partitions=["orfoz"], max_cores=112, max_time="01:00:00")
    bad = GOOD.replace("--ntasks-per-node=112", "--ntasks-per-node=110")
    r = call("submit_job", {"script": bad}).structured_content
    assert not r["submitted"] and r["check"]["problems"]
    no_partition = GOOD.replace("#SBATCH -p orfoz\n", "")
    r = call("submit_job", {"script": no_partition}).structured_content
    assert not r["submitted"] and "acknowledge_warnings" in r["reason"]
    r = call("submit_job", {"script": no_partition, "acknowledge_warnings": True})
    assert r.structured_content["submitted"] is True
    assert r.structured_content["warnings_acknowledged"]


def test_folders_outside_the_users_scratch_are_refused(cluster):
    tmp_path, _, _ = cluster
    settings(tmp_path, partitions=["orfoz"], max_cores=112, max_time="01:00:00")
    for wd in ("/arf/scratch/other/x", "/arf/scratch/tester/../other",
               "/arf/home/tester/run", "relative/dir", "/arf/scratch/tester/a b"):
        r = call("submit_job", {"script": GOOD, "workdir": wd})
        assert r.is_error and "workdir must be a folder under" in r.content[0].text, wd
    chdir = GOOD.replace("#SBATCH -t", "#SBATCH -D /arf/scratch/other\n#SBATCH -t")
    r = call("submit_job", {"script": chdir})
    assert r.is_error and "--chdir must be under" in r.content[0].text
    assert not (tmp_path / "stub.log.submit").exists()


def test_bad_settings_are_an_error_not_a_wider_limit(cluster):
    tmp_path, _, _ = cluster
    settings(tmp_path, partitons=["orfoz"])
    r = call("submit_job", {"script": GOOD})
    assert r.is_error and "unknown setting submit.partitons" in r.content[0].text
    settings(tmp_path, max_cores="lots")
    assert call("submit_limits").is_error


def test_cancel_only_what_was_submitted_here(cluster):
    tmp_path, _, _ = cluster
    settings(tmp_path, partitions=["orfoz"], max_cores=112, max_time="01:00:00")
    r = call("cancel_job", {"job_id": "777"})
    assert r.is_error and "not submitted with submit_job" in r.content[0].text
    call("submit_job", {"script": GOOD})
    r = call("cancel_job", {"job_id": "4243"})
    assert not r.is_error, r.content
    assert r.structured_content["was"]["state"] == "PENDING"
    assert (tmp_path / "stub.log.scancel").read_text().split() == ["4243"]
    for bad in ("4243 777", "-u tester", "4243;id", "", "777,778"):
        assert call("cancel_job", {"job_id": bad}).is_error, bad
    assert submit.read_log()[-1]["action"] == "cancel"


def test_cancel_own_still_refuses_other_peoples_jobs(cluster):
    tmp_path, _, _ = cluster
    settings(tmp_path, cancel="own")
    assert not call("cancel_job", {"job_id": "777"}).is_error
    r = call("cancel_job", {"job_id": "5000"})
    assert r.is_error and "not yours" in r.content[0].text
    assert (tmp_path / "stub.log.scancel").read_text().split() == ["777"]


def test_a_change_to_the_settings_applies_only_from_the_next_session(cluster):
    """An assistant that edits the file cannot widen its own limits while it runs."""
    tmp_path, _, _ = cluster
    r = call("submit_job", {"script": GOOD})
    assert not r.structured_content["submitted"]
    assert "settings_file_changed" not in call("submit_limits").structured_content
    settings(tmp_path, read=False, partitions=["orfoz"], max_cores=112, max_time="01:00:00")
    r = call("submit_job", {"script": GOOD})
    assert not r.structured_content["submitted"], "a change mid-session widened the limits"
    assert any("orfoz is not in the allowed" in x for x in r.structured_content["over_limits"])
    shown = call("submit_limits").structured_content
    assert shown["limits"]["partitions"] == ["debug"]
    assert "next session" in shown["settings_file_changed"]
    server.read_limits()  # a new session
    assert call("submit_job", {"script": GOOD}).structured_content["submitted"]
    assert "settings_file_changed" not in call("submit_limits").structured_content


def test_a_broken_settings_file_mid_session_changes_nothing(cluster):
    tmp_path, _, _ = cluster
    settings(tmp_path, partitions=["orfoz"], max_cores=112, max_time="01:00:00")
    settings(tmp_path, read=False, partitons=["orfoz"])
    assert call("submit_job", {"script": GOOD}).structured_content["submitted"]
    server.read_limits()
    r = call("submit_job", {"script": GOOD})
    assert r.is_error and "start a new session" in r.content[0].text


def test_limits_tool_shows_the_settings(cluster):
    r = call("submit_limits").structured_content
    assert r["limits"]["partitions"] == ["debug"] and r["settings_file_exists"] is False
    assert "[submit]" in r["example_settings"]
    assert r["this_session"] == {"jobs_submitted": 0, "jobs_left": 3}


def test_array_sizes():
    assert submit.array_size("0-9") == 10
    assert submit.array_size("1,3,5") == 3
    assert submit.array_size("1-10:2") == 5
    assert submit.array_size("0-99%10") == 100
    assert submit.array_size("5-1") is None and submit.array_size("x") is None


def test_a_link_out_of_scratch_is_caught_on_the_cluster(cluster):
    tmp_path, _, fake = cluster
    settings(tmp_path, partitions=["orfoz"], max_cores=112, max_time="01:00:00")
    (tmp_path / "elsewhere").mkdir()
    (fake / "arf/scratch/tester/link").symlink_to(tmp_path / "elsewhere")
    r = call("submit_job", {"script": GOOD, "workdir": "/arf/scratch/tester/link"})
    assert r.is_error and "is not under" in r.content[0].text
    assert not (tmp_path / "stub.log.submit").exists()


# --- a job that has waited long is not cancelled at first ---------------------------

def waiting(accrue="2026-12-22T12:00:00", state="PENDING", reason="Priority",
            eligible="2026-12-22T11:00:00"):
    return {"JobId": "777", "JobState": state, "Reason": reason,
            "SubmitTime": "2026-12-22T10:00:00", "EligibleTime": eligible,
            "AccrueTime": accrue}


NOW = "2026-12-25T12:00:00"


def test_long_wait():
    text = submit.long_wait(waiting(), NOW)
    assert text.startswith("Not cancelled: job 777 has waited 3 days in the queue "
                           "(since 2026-12-22 12:00)")
    assert "this one has 21% of it" in text and "confirm_long_wait=true" in text
    assert "scontrol update JobId=777 TimeLimit=HH:MM:SS" in text
    assert submit.long_wait(waiting(accrue="2026-12-25T02:00:00"), NOW) is None  # 10 h
    assert submit.long_wait(waiting(state="RUNNING"), NOW) is None
    assert submit.long_wait(waiting(reason="JobHeldUser"), NOW) is None
    assert submit.long_wait(waiting(reason="DependencyNeverSatisfied"), NOW) is None
    # Waiting on a dependency or a begin time gains no age.
    assert submit.long_wait(waiting(accrue="Unknown", eligible="Unknown"), NOW) is None
    assert "since 2026-12-22 11:00" in submit.long_wait(waiting(accrue="Unknown"), NOW)
    assert "100% of it" in submit.long_wait(waiting(accrue="2026-11-01T00:00:00"), NOW)


def test_cancel_holds_back_a_long_wait_until_confirmed(cluster):
    tmp_path, _, _ = cluster
    settings(tmp_path, cancel="own")
    bin_ = tmp_path / "bin"
    (bin_ / "date").write_text(f"#!/bin/sh\necho {NOW}\n")
    (bin_ / "scontrol").write_text(
        "#!/bin/sh\necho 'JobId=777 JobName=wait job UserId=tester(1) JobState=PENDING "
        "Reason=Priority SubmitTime=2026-12-22T10:00:00 EligibleTime=2026-12-22T10:00:00 "
        "AccrueTime=2026-12-22T10:00:00 TimeLimit=1-00:00:00'\n")
    for f in ("date", "scontrol"):
        (bin_ / f).chmod(0o755)
    r = call("cancel_job", {"job_id": "777"})
    assert r.is_error and "has waited 74 hours" in r.content[0].text
    assert not (tmp_path / "stub.log.scancel").exists()
    assert submit.read_log()[-1]["action"] == "cancel-held-back"
    r = call("cancel_job", {"job_id": "777", "confirm_long_wait": True})
    assert not r.is_error, r.content
    assert (tmp_path / "stub.log.scancel").read_text().split() == ["777"]
    assert submit.read_log()[-1]["action"] == "cancel"
