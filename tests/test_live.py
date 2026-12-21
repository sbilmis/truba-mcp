"""Live tests against a TRUBA login node. Read-only, nothing is submitted, unless
TRUBA_LIVE_JOBS=1 is also set: then a few tiny jobs are submitted and cancelled
(see "real jobs" at the end).

Skipped unless TRUBA_LIVE=1. They run as the account TRUBA_HOST logs in to,
which must be a normal user (the server refuses root anyway):

    TRUBA_LIVE=1 TRUBA_HOST=USERNAME@172.16.6.11 uv run pytest tests/test_live.py -v

Estimates use QOS "normal" (TRUBA_DEFAULT_QOS), what a regular user gets.
The TRUBA VPN must be connected on this machine, and only on this machine.
"""

import asyncio
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters

from truba_mcp import rules, server
from truba_mcp.remote import Remote, RemoteError

pytestmark = pytest.mark.skipif(os.environ.get("TRUBA_LIVE") != "1",
                                reason="live cluster tests: set TRUBA_LIVE=1 and TRUBA_HOST")
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def live_remote():
    host = os.environ.get("TRUBA_HOST")
    if not host:
        pytest.skip("TRUBA_HOST is not set")
    mp = pytest.MonkeyPatch()
    mp.setattr(server, "remote", Remote(host=host))
    mp.setenv("TRUBA_DEFAULT_QOS", os.environ.get("TRUBA_DEFAULT_QOS", "normal"))
    yield server.remote
    mp.undo()


def call(name, args=None):
    async def go():
        async with Client(server.mcp) as c:
            return await c.call_tool(name, args or {}, read_timeout_seconds=180)
    return asyncio.run(go())


def ok(name, args=None):
    r = call(name, args)
    assert not r.is_error, f"{name} {args}: {r.content[0].text}"
    return r.structured_content


def err(name, args=None) -> str:
    r = call(name, args)
    assert r.is_error, f"{name} {args} should fail but returned {r.structured_content}"
    return r.content[0].text


def sh(script: str) -> str:
    """A direct read-only command through the same runner, to cross-check tools."""
    return asyncio.run(server.remote.run(script)).stdout


# --- identity and safety -------------------------------------------------------

def test_logged_in_as_a_normal_user():
    info = ok("check_connection")
    assert info["user"] and info["user"] != "root"
    assert sh("id -u").strip() != "0"
    assert info["login_node"].startswith("arf-ui")


def test_root_destination_is_refused_before_any_connection():
    # 192.0.2.1 is a documentation address: even a bug could not reach TRUBA.
    with pytest.raises(RemoteError, match="normal user account"):
        asyncio.run(Remote(host="root@192.0.2.1").run("id"))


# --- quota -----------------------------------------------------------------------

def test_quota_report_has_every_section():
    text = ok("quota")["result"]
    for heading in ("Core-hours", "Cores at the same time", "QOS and job limits", "Disk"):
        assert heading in text


def test_quota_for_an_account_you_are_not_in():
    assert "not in Slurm account" in err("quota", {"account": "no_such_acct_zz"})
    assert "Not a Slurm account" in err("quota", {"account": "a;id"})


# --- jobs ------------------------------------------------------------------------

def test_my_jobs_matches_squeue():
    n = int(sh('squeue -h -u "$(id -un)" | wc -l').strip())
    for state in ("all", "pending", "running"):
        ok("my_jobs", {"state": state})
    assert ok("my_jobs")["count"] == n


def test_unknown_and_malformed_job_ids():
    assert "not in the queue" in err("why_pending", {"job_id": "1"})
    for bad in ("abc", "1 2", "1;id", "$(id)", ""):
        assert "Not a Slurm job ID" in err("job_details", {"job_id": bad})


def test_job_history_filters():
    h = ok("job_history", {"days": 90, "max_jobs": 500})
    assert h["total"] == sum(h["by_state"].values())
    assert len(ok("job_history", {"days": 90, "max_jobs": 1})["jobs"]) <= 1
    for j in ok("job_history", {"days": 90, "state": "FAILED"})["jobs"]:
        assert j["state"].startswith("FAILED")
    assert "between 1 and 90" in err("job_history", {"days": 0})
    assert "Not a Slurm state" in err("job_history", {"state": "FAILED;id"})


def test_finished_job_efficiency_and_details():
    jobs = ok("job_history", {"days": 90, "max_jobs": 500})["jobs"]
    done = [j for j in jobs if j["state"] in ("COMPLETED", "TIMEOUT", "FAILED")]
    if not done:
        pytest.skip("no finished jobs in the last 90 days")
    jid = done[0]["job_id"]
    assert f"Job ID: {jid}" in ok("job_efficiency", {"job_id": jid})["result"]
    # Slurm keeps a finished job in memory for at least MinJobAge (300 s on
    # TRUBA), often longer; after that job_details points to job_history.
    r = call("job_details", {"job_id": jid})
    if r.is_error:
        assert "job_history" in r.content[0].text
    else:
        assert r.structured_content["jobs"][0]["JobState"] == done[0]["state"]


# --- partitions and modules ------------------------------------------------------------

def test_partitions_are_consistent():
    parts = {p["partition"]: p for p in ok("partitions")["partitions"]}
    assert {"hamsi", "orfoz", "barbun", "debug"} <= set(parts)
    assert sum(p["default"] for p in parts.values()) == 1
    for p in parts.values():
        a, i, o, t = (int(p[k]) for k in ("cores_allocated", "cores_idle",
                                           "cores_other", "cores_total"))
        assert a + i + o == t, p["partition"]
    # The rules module's figures still match the live cluster.
    assert parts["debug"]["time_limit"] == "4:00:00"
    for name in ("hamsi", "orfoz", "barbun"):
        assert rules.walltime_seconds(parts[name]["time_limit"]) == rules.MAX_WALLTIME_S


def test_find_module():
    assert ok("find_module", {"name": "gromacs"})["count"] > 0
    assert ok("find_module", {"name": "zzz-no-such-module"})["count"] == 0
    assert "Not a module name" in err("find_module", {"name": "a;id"})


# --- files -------------------------------------------------------------------------

def test_listing_home_and_scratch():
    home = sh('realpath "$HOME"').strip()
    assert ok("list_files", {"path": "~", "max_entries": 3})["path"] == home
    scratch = ok("list_files", {"path": "/arf/scratch/" + sh("id -un").strip()})
    assert scratch["path"].startswith("/arf/scratch/")


@pytest.mark.parametrize("path", ["../", "/etc", "/arf/scratch", "/tmp", "~/../.."])
def test_listing_outside_is_refused(path):
    assert "can be read" in err("list_files", {"path": path})


def test_reading_text_with_head_tail_and_byte_limit():
    head = ok("read_file", {"path": "~/.bashrc", "head_lines": 1})
    tail = ok("read_file", {"path": "~/.bashrc", "tail_lines": 1})
    assert head["content"].count("\n") <= 1 and tail["content"].count("\n") <= 1
    cut = ok("read_file", {"path": "~/.bashrc", "max_bytes": 10})
    assert len(cut["content"].encode()) <= 10


@pytest.mark.parametrize("path, message", [
    ("~/.ssh/authorized_keys", "Refusing"),
    ("~/.ssh", "Refusing"),
    ("~/.Xauthority", "Refusing"),
    ("~/.bash_history", "Refusing"),
    ("/etc/passwd", "can be read"),
    ("/arf/home", "can be read"),
    ("~/no-such-file-zz", "No such file"),
    ("~", "Not a file"),
])
def test_reading_is_refused(path, message):
    assert message in err("read_file", {"path": path})


def test_binary_file_is_not_shown():
    if sh("test -f ~/truba-tools/.git/index && echo yes").strip() != "yes":
        pytest.skip("~/truba-tools is not cloned on the cluster")
    f = ok("read_file", {"path": "~/truba-tools/.git/index"})
    assert f["binary"] is True and f["content"] == ""


# --- job scripts: TRUBA's own verdict versus the local rules --------------------

def job(*directives, shebang=True):
    lines = (["#!/bin/bash"] if shebang else []) + [f"#SBATCH {d}" for d in directives]
    return "\n".join(lines + ["srun hostname", ""])


# (name, script) pairs that should be accepted, then ones that should be refused.
VALID = [
    ("hamsi 56", job("-p hamsi", "-N 1", "--ntasks-per-node=56", "-t 01:00:00")),
    ("orfoz 56", job("-p orfoz", "-N 1", "--ntasks-per-node=56", "-t 01:00:00")),
    ("orfoz 2x112", job("-p orfoz", "-N 2", "--ntasks-per-node=112", "-t 01:00:00")),
    ("barbun 20", job("-p barbun", "-N 1", "--ntasks-per-node=20", "-t 01:00:00")),
    ("barbun 40", job("-p barbun", "-N 1", "--ntasks-per-node=40", "-t 01:00:00")),
    ("akya 1 GPU", job("-p akya-cuda", "-N 1", "--gres=gpu:1", "--ntasks-per-node=10", "-t 1:00:00")),
    ("akya 2 GPU", job("-p akya-cuda", "-N 1", "--gres=gpu:2", "--ntasks-per-node=20", "-t 1:00:00")),
    ("barbun-cuda 1 GPU", job("-p barbun-cuda", "-N 1", "--gres=gpu:1", "--ntasks-per-node=20",
                              "-t 1:00:00")),
    ("barbun-cuda 2 GPU", job("-p barbun-cuda", "-N 1", "--gres=gpu:2", "--ntasks-per-node=40",
                              "-t 1:00:00")),
    ("debug 1 core", job("-p debug", "-n 1", "-t 00:30:00")),
    ("smp 500G", job("-p smp", "-n 1", "--mem=500G", "-t 1-00:00:00")),
    ("hamsi 3 days", job("-p hamsi", "-N 1", "--ntasks-per-node=56", "-t 3-00:00:00")),
    ("hamsi 180G", job("-p hamsi", "-N 1", "--ntasks-per-node=56", "--mem=180G", "-t 1:00:00")),
]
INVALID = [
    ("hamsi 4 cores", job("-p hamsi", "-N 1", "-n 4", "-t 01:00:00")),
    ("hamsi without -N", job("-p hamsi", "--ntasks-per-node=56", "-t 01:00:00")),
    ("hamsi -N 1-2", job("-p hamsi", "-N 1-2", "--ntasks-per-node=56", "-t 01:00:00")),
    ("orfoz without -N", job("-p orfoz", "--ntasks-per-node=112", "-t 01:00:00")),
    ("barbun without -N", job("-p barbun", "--ntasks-per-node=20", "-t 01:00:00")),
    ("akya without -N", job("-p akya-cuda", "--gres=gpu:1", "--ntasks-per-node=10",
                            "-t 1:00:00")),
    ("no partition, no -N", job("--ntasks-per-node=112", "-t 01:00:00")),
    ("orfoz 60 cores", job("-p orfoz", "-N 1", "--ntasks-per-node=60", "-t 01:00:00")),
    ("barbun 30 cores", job("-p barbun", "-N 1", "--ntasks-per-node=30", "-t 01:00:00")),
    ("akya 1 GPU 20 cores", job("-p akya-cuda", "-N 1", "--gres=gpu:1", "--ntasks-per-node=20",
                                "-t 1:00:00")),
    ("barbun-cuda 1 GPU 10 cores", job("-p barbun-cuda", "-N 1", "--gres=gpu:1",
                                       "--ntasks-per-node=10", "-t 1:00:00")),
    ("akya 5 GPUs", job("-p akya-cuda", "-N 1", "--gres=gpu:5", "--ntasks-per-node=50", "-t 1:00:00")),
    ("akya without GPU", job("-p akya-cuda", "-N 1", "--ntasks-per-node=10", "-t 1:00:00")),
    ("debug 5 hours", job("-p debug", "-n 1", "-t 05:00:00")),
    ("hamsi 4 days", job("-p hamsi", "-N 1", "--ntasks-per-node=56", "-t 4-00:00:00")),
    ("hamsi 500G", job("-p hamsi", "-N 1", "--ntasks-per-node=56", "--mem=500G", "-t 1:00:00")),
    ("kolyoz-cuda (ARF-ACC)", job("-p kolyoz-cuda", "--gres=gpu:1", "-t 1:00:00")),
    ("no #! line", job("-p hamsi", "-N 1", "--ntasks-per-node=56", "-t 1:00:00", shebang=False)),
    ("runs from home", job("-p hamsi", "-N 1", "--ntasks-per-node=56", "-t 1:00:00",
                           "--chdir=/arf/home/USER")),
]


@pytest.mark.parametrize("name, script", VALID + INVALID, ids=[n for n, _ in VALID + INVALID])
def test_rules_agree_with_truba(name, script):
    user = sh("id -un").strip()
    r = ok("check_job_script", {"script": script.replace("USER", user)})
    assert r["qos_used"] == "normal"
    should_pass = (name, script) in VALID
    verdict = f"TRUBA said: {r['sbatch_test_only_output']!r}; local problems: {r['problems']}"
    assert r["accepted"] is should_pass, verdict
    assert (r["problems"] == []) is should_pass, verdict
    if should_pass:
        start = datetime.fromisoformat(r["estimate"]["start"])
        assert start > datetime.now() - timedelta(days=1)


def test_anticipate_scripts_from_the_cluster():
    if sh("test -d ~/truba-tools/anticipate/jobs && echo yes").strip() != "yes":
        pytest.skip("~/truba-tools is not cloned on the cluster")
    for f in sorted((REPO / "anticipate" / "jobs").glob("*.slurm")):
        r = ok("check_job_script", {"script_path": f"~/truba-tools/anticipate/jobs/{f.name}"})
        assert r["accepted"], (f.name, r["sbatch_test_only_output"])


def test_estimate_matches_a_direct_sbatch_test_only():
    s = job("-p orfoz", "-N 1", "--ntasks-per-node=112", "-t 02:00:00")
    r = ok("check_job_script", {"script": s})
    direct = sh("sbatch --test-only --qos=normal --chdir=/arf/scratch/$(id -un) -p orfoz -N 1 "
                "--ntasks-per-node=112 -t 02:00:00 --wrap=hostname 2>&1")
    assert f"in partition {r['estimate']['partition']}" in direct
    t_tool = datetime.fromisoformat(r["estimate"]["start"])
    t_direct = datetime.fromisoformat(direct.split(" to start at ")[1].split()[0])
    assert abs(t_tool - t_direct) < timedelta(hours=1)
    end = datetime.fromisoformat(r["estimate"]["end_at_latest"])
    assert end - t_tool == timedelta(hours=2)


def test_test_only_submits_nothing():
    before = sh('squeue -h -u "$(id -un)" | wc -l').strip()
    ok("check_job_script", {"script": job("-p debug", "-n 1", "-t 00:10:00")})
    assert sh('squeue -h -u "$(id -un)" | wc -l').strip() == before


def test_unlisted_sbatch_options_are_refused():
    for opts in ({"wrap": "id"}, {"output": "/tmp/x"}, {"chdir": "/arf/home"}):
        assert "not allowed" in err("check_job_script", {"script": job(), "options": opts})
    for opts in ({"time": "1:00; id"}, {"partition": "hamsi orfoz"}, {"qos": "$(id)"}):
        assert "Unusual characters" in err("check_job_script",
                                           {"script": job(), "options": opts})


# --- connection handling -----------------------------------------------------------

def test_parallel_calls_share_the_connection():
    async def go():
        async with Client(server.mcp) as c:
            names = ["my_jobs", "partitions", "check_connection", "why_pending",
                     "job_history", "find_module"]
            args = [{}, {}, {}, {}, {"days": 7}, {"name": "python"}]
            return await asyncio.gather(*(c.call_tool(n, a, read_timeout_seconds=180)
                                          for n, a in zip(names, args)))
    results = asyncio.run(go())
    assert not any(r.is_error for r in results), [r.content for r in results if r.is_error]


def test_recovers_after_the_shared_connection_is_closed():
    asyncio.run(server.remote.drop_connection())
    t = time.time()
    ok("check_connection")
    assert time.time() - t < 30


def test_calls_are_fast_on_a_warm_connection():
    ok("check_connection")
    for name, args in [("my_jobs", {}), ("partitions", {}), ("quota", {})]:
        t = time.time()
        ok(name, args)
        assert time.time() - t < 15, name


def test_the_installed_command_over_stdio():
    params = StdioServerParameters(
        command="uv", args=["run", "-q", "--directory", str(REPO), "truba-mcp"],
        env={**os.environ, "TRUBA_HOST": server.remote.host})

    async def go():
        async with Client(params) as c:
            tools = (await c.list_tools()).tools
            r = await c.call_tool("check_connection", {}, read_timeout_seconds=120)
            return tools, r
    tools, r = asyncio.run(go())
    assert len(tools) == 13 and not r.is_error


# --- real jobs: submitted, then cancelled -----------------------------------------
# Only with TRUBA_LIVE_JOBS=1. Three tiny jobs (1 core, 5 minutes, `sleep 60`) on
# the debug partition with QOS normal, in /arf/scratch/USERNAME/truba-mcp-tests:
# one held, one that may begin only in an hour, one waiting its turn. They are
# cancelled by job ID, so none should start; if the last one does, it sleeps 60 s
# on one core.

needs_jobs = pytest.mark.skipif(os.environ.get("TRUBA_LIVE_JOBS") != "1",
                                reason="submits real jobs: set TRUBA_LIVE_JOBS=1")

SUBMIT = r'''d=/arf/scratch/$(id -un)/truba-mcp-tests
mkdir -p "$d" && cd "$d" || exit 1
cat > job.sh <<'JOB'
#!/bin/bash
#SBATCH -J mcp-test
#SBATCH -p debug
#SBATCH -n 1
#SBATCH -t 00:05:00
#SBATCH --qos=normal
#SBATCH -o slurm-%j.out
echo "truba-mcp test job $SLURM_JOB_ID on $(hostname)"
sleep 60
JOB
echo held=$(sbatch --parsable --hold -J mcp-test-held job.sh)
echo begin=$(sbatch --parsable --begin=now+1hour -J mcp-test-begin job.sh)
echo queue=$(sbatch --parsable -J mcp-test-queue job.sh)
'''


@pytest.fixture(scope="module")
def test_jobs():
    out = sh(SUBMIT)
    ids = {k: v for k, v in (w.split("=", 1) for w in out.split() if "=" in w) if v.isdigit()}
    try:
        assert set(ids) == {"held", "begin", "queue"}, out
        time.sleep(3)
        yield ids
    finally:
        if ids:
            sh("scancel " + " ".join(ids.values()) + " 2>/dev/null; true")


@needs_jobs
def test_real_jobs_in_my_jobs(test_jobs):
    jobs = {j["job_id"]: j for j in ok("my_jobs")["jobs"]}
    assert set(test_jobs.values()) <= set(jobs)
    for jid in test_jobs.values():
        j = jobs[jid]
        assert (j["qos"], j["partition"], j["cpus"]) == ("normal", "debug", "1")
        assert j["work_dir"].endswith("/truba-mcp-tests")
    held, begin = jobs[test_jobs["held"]], jobs[test_jobs["begin"]]
    assert held["reason"] == "JobHeldUser"
    assert held["reason_explained"].endswith(f"scontrol release {test_jobs['held']}")
    assert begin["reason"] == "BeginTime" and begin["start_time"] != "N/A"
    assert jobs[test_jobs["queue"]]["state"] in ("PENDING", "RUNNING")


@needs_jobs
def test_real_jobs_in_why_pending(test_jobs):
    jobs = {j["job_id"]: j for j in ok("why_pending")["jobs"]}
    assert {test_jobs["held"], test_jobs["begin"]} <= set(jobs)
    for j in jobs.values():
        assert "No TRUBA-specific explanation" not in j["reason_explained"], j
    one = ok("why_pending", {"job_id": test_jobs["held"]})["jobs"]
    assert [(j["reason"], j["priority"]) for j in one] == [("JobHeldUser", "0")]


@needs_jobs
def test_real_job_details_with_its_script(test_jobs):
    jid = test_jobs["begin"]
    r = ok("job_details", {"job_id": jid, "include_script": True})
    j = r["jobs"][0]
    assert (j["JobId"], j["JobState"], j["QOS"], j["Reason"]) == (jid, "PENDING", "normal",
                                                                  "BeginTime")
    assert j["StdOut"].endswith(f"/truba-mcp-tests/slurm-{jid}.out")
    assert "#SBATCH --qos=normal" in r["batch_script"] and "sleep 60" in r["batch_script"]


@needs_jobs
def test_check_job_script_reads_the_submitted_file(test_jobs):
    user = sh("id -un").strip()
    r = ok("check_job_script", {"script_path": f"/arf/scratch/{user}/truba-mcp-tests/job.sh"})
    assert r["accepted"] and r["problems"] == [] and r["qos_used"] == "normal"
    assert r["estimate"]["partition"] == "debug"


@needs_jobs
def test_cancelled_jobs_reach_job_history(test_jobs):
    # Runs last among the job tests: it cancels them.
    ids = set(test_jobs.values())
    sh("scancel " + " ".join(ids))
    seen: set[str] = set()
    for _ in range(12):
        seen = {j["job_id"] for j in ok("job_history", {"days": 1, "state": "CANCELLED"})["jobs"]}
        if ids <= seen:
            break
        time.sleep(5)
    assert ids <= seen, f"cancelled {ids}, job_history shows {seen}"
    # Unfiltered history includes jobs cancelled before they became eligible.
    assert ids <= {j["job_id"] for j in ok("job_history", {"days": 1})["jobs"]}
    assert not ids & {j["job_id"] for j in ok("my_jobs")["jobs"]
                      if j["state"] in ("PENDING", "RUNNING")}
    j = ok("job_details", {"job_id": test_jobs["queue"]})["jobs"][0]
    assert j["JobState"] == "CANCELLED"
