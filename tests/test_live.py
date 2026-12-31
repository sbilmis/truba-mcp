"""Live tests against a TRUBA login node. Read-only, nothing is submitted, unless
TRUBA_LIVE_JOBS=1 is also set: then a held job on every partition and two small
debug jobs are submitted and cancelled. TRUBA_LIVE_RUNS=1 also runs a job of
about a minute on every partition (see "real jobs" at the end).

Skipped unless TRUBA_LIVE=1. They run as the account TRUBA_HOST logs in to,
which must be a normal user (the server refuses root anyway):

    TRUBA_LIVE=1 TRUBA_HOST=USERNAME@172.16.6.11 uv run pytest tests/test_live.py -v
    TRUBA_LIVE=1 TRUBA_LIVE_JOBS=1 TRUBA_LIVE_RUNS=1 TRUBA_HOST=... uv run pytest tests/test_live.py -v -rs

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

from test_rules import ACC_CASES, ACC_MEMORY_CASES, GPU_CASES, MEMORY_CASES
from test_server import READ_TOOLS
from truba_mcp import rules, server
from truba_mcp import submit as submit_settings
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
    acc = os.environ.get("TRUBA_ACC_HOST")
    mp.setattr(server, "acc_remote", Remote(host=acc) if acc else None)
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


def ok_text(name, args=None) -> str:
    r = call(name, args)
    assert not r.is_error, f"{name} {args}: {r.content[0].text}"
    return r.content[0].text


def err(name, args=None) -> str:
    r = call(name, args)
    assert r.is_error, f"{name} {args} should fail but returned {r.structured_content}"
    return r.content[0].text


def sh(script: str) -> str:
    """A direct read-only command through the same runner, to cross-check tools."""
    return asyncio.run(server.remote.run(script)).stdout


# --- identity and safety -------------------------------------------------------

def test_logged_in_as_a_normal_user():
    info = ok("check_connection")["clusters"][0]
    assert info["cluster"] == "arf"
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
    for name, mb in rules.MAX_MEM_PER_CPU_MB.items():
        if name in parts or rules.cluster_of(name) == "arf":
            assert parts[name]["max_mem_per_cpu_mb"] == str(mb), name


def test_reservations_match_scontrol():
    """Maintenance and other reservations, as this user sees them; there were none
    when this was written (2026-12-25), so a planned one is checked offline. ARF
    hides from users the reservations they may not use (PrivateData, 2026-12-30),
    and the tool must say so rather than that none is planned."""
    names = {line.split()[0].split("=", 1)[1]
             for line in sh("scontrol show reservation -o 2>/dev/null").splitlines()
             if line.startswith("ReservationName=")}
    private = sh("scontrol show config | sed -n 's/^PrivateData *= *//p'").strip().split(",")
    hidden = "reservations" in private or "all" in private
    out = ok("partitions", {"cluster": "arf"})
    assert {r["name"] for r in out["reservations"]} == names
    assert (out.get("reservations_hidden_on") == ["arf"]) == hidden
    if hidden:
        assert "only the reservations they may use" in out["note"]
        assert "No maintenance" not in out["note"]
    elif not names:
        assert "No maintenance or other reservation is planned" in out["note"]
    for r in out["reservations"]:
        assert r["partitions"] or not r["start"], r


def test_announcements_match_truba_login_script():
    """The box TRUBA's announcement script draws at login, read as text."""
    titles = sh("f=/arf/scripts/login/script_duyuru.sh; [ -r $f ] && "
                "grep -v '^[[:space:]]*#' $f | grep -o -- '--title \"[^\"]*\"' | "
                "cut -d'\"' -f2").split("\n")
    titles = [x.strip() for x in titles if x.strip()]
    out = ok("announcements", {"cluster": "arf"})
    got = [a["title"] for a in out["announcements"]]
    for title in titles:
        assert title in got, (title, got)
    for a in out["announcements"]:
        assert a["text"] and "\x1b" not in a["text"], a
    assert "login_ends_session" not in out and "box_not_read" not in out
    assert "Account:" in out["login_text"]["arf"]
    cc = ok("check_connection")
    assert set(got) <= {a["title"] for a in cc["announcements"]}


def test_default_time_is_what_the_rules_say():
    for p in ok("partitions", {"cluster": "arf"})["partitions"]:
        assert rules.walltime_seconds(p["default_time"]) == \
            rules.DEFAULT_TIME_S[p["partition"]], p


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
    assert (rule_problems(r) == []) is should_pass, verdict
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
        env={**{k: v for k, v in os.environ.items() if k != "TRUBA_ALLOW_SUBMIT"},
             "TRUBA_HOST": server.remote.host})

    async def go():
        async with Client(params) as c:
            tools = (await c.list_tools()).tools
            r = await c.call_tool("check_connection", {}, read_timeout_seconds=120)
            return tools, r
    tools, r = asyncio.run(go())
    assert {t.name for t in tools} == READ_TOOLS and not r.is_error


# --- real jobs, on every partition a regular user can use ------------------------
# TRUBA_LIVE_JOBS=1: on each partition, the smallest job TRUBA accepts, submitted
# held (a held job never starts), plus two on debug: one that may begin only in an
# hour and one waiting its turn (it may start: 1 core, about a minute). QOS normal,
# in /arf/scratch/USERNAME/truba-mcp-tests; all are cancelled by job ID.
#
# TRUBA_LIVE_RUNS=1: the same jobs run once on each partition, about a minute each
# (56 cores at most, one GPU on the GPU partitions; about 3 core-hours in all). At
# QOS normal Slurm estimates days for most partitions, but small short jobs often
# start in gaps much sooner. The tests wait TRUBA_LIVE_RUN_WAIT minutes (default
# 10) for them to start; a partition whose job has not started by then is skipped,
# with Slurm's reason, and the job is cancelled. TRUBA_LIVE_RUN_PARTITIONS (a
# comma-separated list) runs on those partitions only.

needs_jobs = pytest.mark.skipif(os.environ.get("TRUBA_LIVE_JOBS") != "1",
                                reason="submits real jobs: set TRUBA_LIVE_JOBS=1")
needs_runs = pytest.mark.skipif(os.environ.get("TRUBA_LIVE_RUNS") != "1",
                                reason="runs real jobs on every partition: set TRUBA_LIVE_RUNS=1")
RUN_WAIT_S = 60 * float(os.environ.get("TRUBA_LIVE_RUN_WAIT", "10"))

# The partitions arf-ui1 to arf-ui5 show a regular user (kolyoz-cuda and
# palamut-cuda are on ARF-ACC).
PARTITIONS = ["debug", "hamsi", "orfoz", "barbun", "smp", "akya-cuda", "barbun-cuda"]
RUN_PARTITIONS = [p for p in os.environ.get("TRUBA_LIVE_RUN_PARTITIONS", "").split(",")
                  if p.strip()] or PARTITIONS
GPU_PARTITIONS = {p for p in rules.GPUS_PER_NODE if rules.cluster_of(p) == "arf"}


def smallest(partition: str) -> tuple[list[str], int]:
    """The smallest job TRUBA accepts on a partition, from the rules module (so
    a real submission checks those rules too): its #SBATCH lines and cores."""
    if partition in rules.CPUS_PER_GPU:
        n = rules.CPUS_PER_GPU[partition]
        return ["-N 1", f"--ntasks-per-node={n}", "--gres=gpu:1"], n
    if partition in rules.CORES_PER_NODE:
        n = min(rules.CORES_PER_NODE[partition])
        return ["-N 1", f"--ntasks-per-node={n}"], n
    return ["-n 1"], 1


def cores(partition: str) -> str:
    return str(smallest(partition)[1])


WORK = r'''echo "truba-mcp test job $SLURM_JOB_ID: partition $SLURM_JOB_PARTITION, node $SLURMD_NODENAME, $SLURM_NTASKS tasks, GPUs ${CUDA_VISIBLE_DEVICES:-none}"
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then nvidia-smi -L; fi
end=$((SECONDS + 20)); while [ $SECONDS -lt $end ]; do :; done
sleep 40
echo done
'''


def job_script(partition: str) -> str:
    lines = ["#!/bin/bash", "#SBATCH -J mcp-test", f"#SBATCH -p {partition}",
             *(f"#SBATCH {d}" for d in smallest(partition)[0]),
             "#SBATCH -t 00:03:00", "#SBATCH --qos=normal", "#SBATCH -o slurm-%j.out"]
    return "\n".join(lines) + "\n" + WORK


def submit(lines: list[str]) -> dict[str, str]:
    """Run `echo KEY=$(sbatch --parsable ...)` lines in the test folder; the IDs."""
    out = sh('cd "/arf/scratch/$(id -un)/truba-mcp-tests" || exit 1\n' + "\n".join(lines))
    ids = {}
    for line in out.splitlines():
        key, _, value = line.partition("=")
        ids[key] = value.split(";")[0].strip()
    bad = {k: v for k, v in ids.items() if not v.isdigit()}
    good = [v for v in ids.values() if v.isdigit()]
    if bad and good:
        sh("scancel " + " ".join(good) + " 2>/dev/null; true")
    assert ids and not bad, f"sbatch refused: {bad or out}"
    return ids


def test_every_partition_has_a_test_job():
    # Read-only: when TRUBA adds or removes a partition, the job tests follow.
    parts = ok("partitions", {"cluster": "arf"})["partitions"]
    assert {p["partition"] for p in parts} == set(PARTITIONS)


@pytest.fixture(scope="module")
def test_dir():
    """Write job-PARTITION.sh for every partition into the test folder."""
    files = "".join(f"cat > job-{p}.sh <<'JOB'\n{job_script(p)}JOB\n" for p in PARTITIONS)
    d = sh('d=/arf/scratch/$(id -un)/truba-mcp-tests\nmkdir -p "$d" && cd "$d" || exit 1\n'
           + files + 'echo "$d"').strip().splitlines()[-1]
    assert d.endswith("/truba-mcp-tests"), d
    return d


@pytest.fixture(scope="module")
def test_jobs(test_dir):
    ids: dict[str, str] = {}
    try:
        ids = submit([f"echo held-{p}=$(sbatch --parsable --hold -J mcp-test-held "
                      f"job-{p}.sh 2>&1)" for p in PARTITIONS] +
                     ["echo begin=$(sbatch --parsable --begin=now+1hour -J mcp-test-begin "
                      "job-debug.sh 2>&1)",
                      "echo queue=$(sbatch --parsable -J mcp-test-queue job-debug.sh 2>&1)"])
        time.sleep(3)
        yield ids
    finally:
        if ids:
            sh("scancel " + " ".join(ids.values()) + " 2>/dev/null; true")


@needs_jobs
def test_real_jobs_in_my_jobs(test_jobs):
    jobs = {j["job_id"]: j for j in ok("my_jobs")["jobs"]}
    assert set(test_jobs.values()) <= set(jobs)
    for p in PARTITIONS:
        j = jobs[test_jobs[f"held-{p}"]]
        assert (j["state"], j["partition"], j["qos"], j["cpus"], j["nodes"]) == (
            "PENDING", p, "normal", cores(p), "1"), j
        assert j["gres"] == ("gres:gpu:1" if p in GPU_PARTITIONS else "N/A"), j
        assert j["work_dir"].endswith("/truba-mcp-tests"), j
        assert j["reason"] == "JobHeldUser", j
        assert f"scancel {j['job_id']} " in j["reason_explained"], j
    begin = jobs[test_jobs["begin"]]
    assert begin["reason"] == "BeginTime" and begin["start_time"] != "N/A"
    assert jobs[test_jobs["queue"]]["state"] in ("PENDING", "RUNNING")


@needs_jobs
def test_real_jobs_in_why_pending(test_jobs):
    jobs = {j["job_id"]: j for j in ok("why_pending")["jobs"]}
    assert {v for k, v in test_jobs.items() if k != "queue"} <= set(jobs)
    for j in jobs.values():
        assert "No TRUBA-specific explanation" not in j["reason_explained"], j
    for p in GPU_PARTITIONS:
        assert jobs[test_jobs[f"held-{p}"]]["gres"] == "gres:gpu:1"
    one = ok("why_pending", {"job_id": test_jobs["held-akya-cuda"]})
    assert [(j["reason"], j["priority"]) for j in one["jobs"]] == [("JobHeldUser", "0")]
    assert "held job" in one["priority_components"], one


@needs_jobs
@pytest.mark.parametrize("partition", PARTITIONS)
def test_real_job_details_with_its_script(test_jobs, partition):
    jid = test_jobs[f"held-{partition}"]
    r = ok("job_details", {"job_id": jid, "include_script": True})
    j = r["jobs"][0]
    assert (j["JobId"], j["JobState"], j["Partition"], j["QOS"], j["Reason"], j["NumCPUs"]) == (
        jid, "PENDING", partition, "normal", "JobHeldUser", cores(partition)), j
    assert (j.get("TresPerNode") == "gres:gpu:1") is (partition in GPU_PARTITIONS), j
    assert j["StdOut"].endswith(f"/truba-mcp-tests/slurm-{jid}.out")
    assert f"#SBATCH -p {partition}\n" in r["batch_script"]


@needs_jobs
def test_job_waiting_for_its_begin_time(test_jobs):
    j = ok("job_details", {"job_id": test_jobs["begin"]})["jobs"][0]
    assert (j["JobState"], j["Reason"], j["Partition"]) == ("PENDING", "BeginTime", "debug")
    eligible = datetime.fromisoformat(j["EligibleTime"]) - datetime.fromisoformat(j["SubmitTime"])
    assert timedelta(minutes=59) <= eligible <= timedelta(minutes=61), j


@needs_jobs
@pytest.mark.parametrize("partition", PARTITIONS)
def test_check_job_script_reads_the_submitted_file(test_dir, partition):
    r = ok("check_job_script", {"script_path": f"{test_dir}/job-{partition}.sh"})
    assert r["accepted"] and r["problems"] == [] and r["qos_used"] == "normal", r
    assert (r["estimate"]["partition"], str(r["estimate"]["cpus"])) == (
        partition, cores(partition)), r


@needs_jobs
def test_cancelled_jobs_reach_job_history(test_jobs):
    # Runs last among the held-job tests: it cancels them. The debug job that
    # waits its turn may have run and ended already.
    queued = {j["job_id"] for j in ok("my_jobs")["jobs"]}
    ids = {v for v in test_jobs.values() if v in queued}
    assert set(test_jobs.values()) - ids <= {test_jobs["queue"]}
    sh("scancel " + " ".join(ids))
    seen: set[str] = set()
    for _ in range(12):
        seen = {j["job_id"] for j in ok("job_history", {"days": 1, "state": "CANCELLED",
                                                         "max_jobs": 500})["jobs"]}
        if ids <= seen:
            break
        time.sleep(5)
    assert ids <= seen, f"cancelled {ids}, job_history shows {seen}"
    # Unfiltered history includes jobs cancelled before they became eligible;
    # a job that never started was given no cores, but asked for some.
    hist = {j["job_id"]: j for j in ok("job_history", {"days": 1, "max_jobs": 500})["jobs"]}
    for p in PARTITIONS:
        j = hist[test_jobs[f"held-{p}"]]
        assert (j["partition"], j["cpus"], j["cpus_requested"]) == (p, "0", cores(p)), j
    assert not ids & {j["job_id"] for j in ok("my_jobs")["jobs"]
                      if j["state"] in ("PENDING", "RUNNING")}
    j = ok("job_details", {"job_id": test_jobs["held-debug"]})["jobs"][0]
    assert j["JobState"] == "CANCELLED"


@pytest.mark.parametrize("directives, accepted", GPU_CASES,
                         ids=[" ".join(d) for d, _ in GPU_CASES])
def test_gpu_requests_agree_with_truba(directives, accepted):
    # Read-only (sbatch --test-only): TRUBA's verdict on the GPU cases the rules
    # module is tested with offline.
    r = ok("check_job_script", {"script": job(*directives, "-t 00:10:00")})
    verdict = f"TRUBA said: {r['sbatch_test_only_output']!r}; local problems: {r['problems']}"
    assert r["accepted"] is accepted, verdict
    assert (r["problems"] == []) is accepted, verdict


@needs_jobs
def test_memory_raises_the_cores_as_the_rules_say(test_dir):
    # Held jobs (they never start): the cores Slurm sets for memory above
    # MaxMemPerCPU, against cores_after_memory.
    cases = [(d, c) for d, c in MEMORY_CASES if c is not None]
    ids = submit([f"echo m{i}=$(sbatch --parsable --hold -J mcp-test-mem -t 00:03:00 "
                  f"-o /dev/null {' '.join(d)} --wrap='sleep 5' 2>&1)"
                  for i, (d, _) in enumerate(cases)])
    try:
        for i, (d, cores) in enumerate(cases):
            j = ok("job_details", {"job_id": ids[f"m{i}"]})["jobs"][0]
            got = int(j["NumTasks"]) * int(j["CPUs/Task"])
            assert got == cores, (d, j["NumTasks"], j["CPUs/Task"], j.get("MinCPUsNode"))
            lint = rules.check_script(job(*d, "-t 00:03:00"))
            assert lint["cpus_per_node_after_memory"] == got, d
    finally:
        sh("scancel " + " ".join(ids.values()) + " 2>/dev/null; true")


@needs_jobs
def test_held_job_cannot_be_released_but_its_time_limit_can_change(test_dir):
    # TRUBA's submit check refuses scontrol release from users (2026-12-22); the
    # JobHeldUser explanation says so. When this test fails because release
    # works, update that explanation and the tutorial.
    jid = submit(["echo h=$(sbatch --parsable --hold -J mcp-test-release job-debug.sh 2>&1)"])["h"]
    try:
        out = sh(f"scontrol update JobId={jid} TimeLimit=00:02:00 2>&1; "
                 f"squeue -h -j {jid} -o '%l'; scontrol release {jid} 2>&1; "
                 f"sleep 2; squeue -h -j {jid} -o '%T %r'")
        assert "2:00" in out, out
        assert "PENDING JobHeldUser" in out and "time limit" in out, out
    finally:
        sh(f"scancel {jid} 2>/dev/null; true")


@pytest.fixture(scope="module")
def run_jobs(test_dir):
    ids: dict[str, str] = {}
    try:
        ids = submit([f"echo {p}=$(sbatch --parsable -J mcp-test-run job-{p}.sh 2>&1)"
                      for p in RUN_PARTITIONS])
        mine = set(ids.values())
        deadline = time.time() + RUN_WAIT_S
        while True:
            queue = dict(line.split() for line in
                         sh("squeue -h -u \"$(id -un)\" -o '%i %T'").splitlines() if line.strip())
            waiting = [i for i in mine if queue.get(i) == "PENDING"]
            active = [i for i in mine if i in queue and queue[i] != "PENDING"]
            if not waiting and not active:
                break
            # Jobs that started run about a minute, three at most.
            if time.time() > deadline + 240 or (not active and time.time() > deadline):
                break
            time.sleep(30)
        time.sleep(5)
        yield ids
    finally:
        if ids:
            sh("scancel " + " ".join(ids.values()) + " 2>/dev/null; true")


@needs_runs
@pytest.mark.parametrize("partition", PARTITIONS)
def test_a_job_runs_on_every_partition(run_jobs, test_dir, partition):
    if partition not in run_jobs:
        pytest.skip("not in TRUBA_LIVE_RUN_PARTITIONS")
    jid = run_jobs[partition]
    hist = {j["job_id"]: j for j in ok("job_history", {"days": 1, "max_jobs": 500})["jobs"]}
    j = hist.get(jid)
    if j is None or j["state"] == "PENDING":
        w = ok("why_pending", {"job_id": jid})["jobs"][0]
        assert "No TRUBA-specific explanation" not in w["reason_explained"], w
        pytest.skip(f"job {jid} did not start within {RUN_WAIT_S / 60:g} min "
                    f"({w['reason']}; Slurm's estimate: {w['start_time']})")
    assert (j["state"], j["exit_code"], j["partition"], j["cpus"]) == (
        "COMPLETED", "0:0", partition, cores(partition)), j
    eff = ok("job_efficiency", {"job_id": jid})["result"]
    assert "State: COMPLETED" in eff and "CPU Efficiency" in eff, eff
    out = ok("read_file", {"path": f"{test_dir}/slurm-{jid}.out"})["content"]
    assert f"partition {partition}, node {j['node_list']}, {cores(partition)} tasks" in out, out
    if partition in GPU_PARTITIONS:
        assert "GPUs none" not in out and "GPU 0:" in out, out
    assert out.rstrip().endswith("done"), out


# Jobs that fail on purpose (debug, 1 core, 2 minutes at most): why_failed must
# name each cause from the real state and output. The python job writes its
# output under logs/ with %x-%j names, found from its #SBATCH lines; the module
# job starts with #!/bin/bash -l, which gives the job a module command.
FAILING = {
    "module": ("module_not_found", "#!/bin/bash -l", [],
               "module load no-such-program/9.9\nno-such-program --version\n"),
    "python": ("python_error", "#!/bin/bash", ["-o logs/%x-%j.out", "-e logs/%x-%j.err"],
               "python3 -c \"rows = ['1', 'x']; print(sum(int(r) for r in rows))\"\n"),
    "memory": ("out_of_memory", "#!/bin/bash", [],
               "python3 -c \"x = bytearray(6 * 1024**3)\"\n"),
    "timeout": ("time_limit", "#!/bin/bash", ["-t 00:01:00"], "echo working; sleep 150\n"),
}


@pytest.fixture(scope="module")
def failed_jobs(test_dir):
    files = ""
    for name, (_, shebang, extra, body) in FAILING.items():
        lines = [shebang, "#SBATCH -p debug", "#SBATCH -n 1", "#SBATCH --qos=normal",
                 f"#SBATCH -J mcp-test-fail-{name}", "#SBATCH -t 00:02:00",
                 *(f"#SBATCH {x}" for x in extra)]
        files += f"cat > fail-{name}.sh <<'JOB'\n" + "\n".join(lines) + "\n" + body + "JOB\n"
    sh(f'cd "{test_dir}" && mkdir -p logs && {{\n{files}}}')
    ids: dict[str, str] = {}
    try:
        ids = submit([f"echo {n}=$(sbatch --parsable fail-{n}.sh 2>&1)" for n in FAILING])
        deadline = time.time() + RUN_WAIT_S + 240
        while time.time() < deadline:
            if not sh("squeue -h -j " + ",".join(ids.values()) + " -o %i").strip():
                break
            time.sleep(20)
        yield ids
    finally:
        if ids:
            sh("scancel " + " ".join(ids.values()) + " 2>/dev/null; true")


@needs_runs
@pytest.mark.parametrize("name", FAILING)
def test_why_failed_names_the_cause(failed_jobs, test_dir, name):
    jid = failed_jobs[name]
    r = ok("why_failed", {"job_id": jid})
    if r["cause"] == "not_finished":
        pytest.skip(f"job {jid} has not finished: {r['job']['state']}")
    assert r["cause"] == FAILING[name][0], r
    assert r["log_files"]["read"] and r["evidence"], r
    assert r["content_note"]
    if name == "python":
        assert r["log_files"]["error"] == f"{test_dir}/logs/mcp-test-fail-python-{jid}.err"
        assert r["explanation"].endswith("ValueError: invalid literal for int() with base "
                                         "10: 'x'.")
    if name == "module":
        assert "no-such-program/9.9" in r["explanation"]


@needs_jobs
def test_submit_and_cancel_through_the_tools(test_dir, tmp_path, monkeypatch):
    """The opt-in tools on TRUBA: one held debug job (it never runs), submitted
    with submit_job and cancelled with cancel_job by its ID."""
    (tmp_path / "config.toml").write_text(
        '[submit]\npartitions = ["debug"]\nmax_time = "00:05:00"\nmax_cores = 1\n')
    monkeypatch.setenv("TRUBA_MCP_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(server, "_session_submits", 0)
    script = ("#!/bin/bash\n#SBATCH -p debug\n#SBATCH -J mcp-test-submit\n#SBATCH -N 1\n"
              "#SBATCH -n 1\n#SBATCH -t 00:02:00\n#SBATCH --hold\nhostname\n")
    workdir = f"{test_dir}/submit"
    server.enable_submit_tools()
    try:
        big = ok("submit_job", {"script": script.replace("-n 1", "-n 2"), "workdir": workdir})
        assert not big["submitted"] and big["over_limits"] == ["2 cores; at most 1 allowed."]
        r = ok("submit_job", {"script": script, "workdir": workdir})
        assert r["submitted"], r
        job_id = r["job_id"]
        try:
            assert sh(f"cat {r['script_file']}") == script
            line = sh(f"squeue -h -j {job_id} -o '%u %P %r'").split()
            assert line[1:] == ["debug", "JobHeldUser"]
            assert "not submitted with submit_job" in err("cancel_job", {"job_id": "1"})
            # The long-wait check reads these; a held job has gained no age.
            job = sh(f"scontrol show job -o {job_id}")
            assert "AccrueTime=" in job and "EligibleTime=" in job, job
            c = ok("cancel_job", {"job_id": job_id})
        finally:
            sh(f"squeue -h -j {job_id} -o %i | grep -q . && scancel {job_id}; true")
        assert c["cancelled"] and c["was"]["state"] == "PENDING"
        assert [e["action"] for e in submit_settings.read_log()] == ["submit", "cancel"]
    finally:
        server.disable_submit_tools()


# --- ARF-ACC (kolyoz-cuda), with TRUBA_ACC_HOST -----------------------------------

needs_acc = pytest.mark.skipif(not os.environ.get("TRUBA_ACC_HOST"),
                               reason="ARF-ACC tests: set TRUBA_ACC_HOST (cuda-ui)")


def sh_acc(script: str) -> str:
    return asyncio.run(server.acc_remote.run(script)).stdout


@needs_acc
def test_acc_connection_is_a_normal_user_on_the_cuda_cluster():
    clusters = {c["cluster"]: c for c in ok("check_connection")["clusters"]}
    acc = clusters["arf-acc"]
    assert acc["slurm_cluster"] == "cuda" and acc["login_node"] == "cuda-ui"
    assert acc["user"] == clusters["arf"]["user"] != "root"
    assert sh_acc("id -u").strip() != "0"


@needs_acc
def test_acc_partition_figures_match_the_rules():
    parts = {p["partition"]: p for p in ok("partitions", {"cluster": "arf-acc"})["partitions"]}
    k = parts["kolyoz-cuda"]
    assert k["cluster"] == "arf-acc"
    assert k["max_mem_per_cpu_mb"] == str(rules.MAX_MEM_PER_CPU_MB["kolyoz-cuda"])
    assert k["def_mem_per_cpu_mb"] == str(rules.DEF_MEM_PER_CPU_MB["kolyoz-cuda"])
    assert rules.walltime_seconds(k["default_time"]) == rules.DEFAULT_TIME_S["kolyoz-cuda"]
    assert rules.walltime_seconds(k["time_limit"]) == rules.MAX_WALLTIME_S
    nodes = sh_acc("sinfo -h -p kolyoz-cuda -o '%c %m %G' | sort -u")
    for line in nodes.splitlines():
        cpus, mem, gres = line.split()
        assert int(cpus) == rules.NODE_CORES["kolyoz-cuda"], line
        assert int(mem) == rules.NODE_MEM_MB["kolyoz-cuda"], line
        assert int(gres.split(":")[-1]) <= rules.GPUS_PER_NODE["kolyoz-cuda"], line
    features = sh_acc("sinfo -h -p kolyoz-cuda -o '%f' | sort -u").split()
    assert set(features) == set(rules.GPU_TYPES["kolyoz-cuda"])


def rule_problems(r: dict) -> list[str]:
    """check_job_script's problems from TRUBA's submit rules. The account's own
    limit on cores at the same time is left out: sbatch --test-only does not
    check it (a larger job is accepted and never starts), and it depends on the
    account (32 cores on ARF-ACC for the one these tests ran as)."""
    limit = r.get("core_limit", {}).get("cores_at_the_same_time")
    if not isinstance(limit, int):
        return r["problems"]
    return [p for p in r["problems"] if f"at most {limit} cores at the same time" not in p]


@needs_acc
@pytest.mark.parametrize("directives, accepted", ACC_CASES,
                         ids=[" ".join(d[1:]) for d, _ in ACC_CASES])
def test_kolyoz_rules_agree_with_truba(directives, accepted):
    r = ok("check_job_script", {"script": job(*directives, "-t 00:10:00")})
    verdict = f"TRUBA said: {r['sbatch_test_only_output']!r}; local problems: {r['problems']}"
    assert r["cluster"] == "arf-acc"
    assert r["accepted"] is accepted, verdict
    assert (rule_problems(r) == []) is accepted, verdict


@needs_acc
def test_acc_quota_modules_and_queue():
    text = ok_text("quota", {"cluster": "arf-acc"})
    assert "Core-hours" in text and "Disk" in text
    assert ok("find_module", {"name": "nvhpc", "cluster": "arf-acc"})["count"] >= 1
    jobs = ok("my_jobs")
    assert set(jobs["clusters"]) == {"arf", "arf-acc"}


@needs_jobs
@needs_acc
def test_acc_held_job_memory_and_tools(test_dir):
    # Held jobs on kolyoz-cuda (they never start): the CPUs Slurm sets for
    # memory, against the rules; the job is found on ARF-ACC by the tools.
    ids = {}
    try:
        for i, (d, _) in enumerate(ACC_MEMORY_CASES):
            out = sh_acc(f"cd {test_dir} && sbatch --parsable --hold -J mcp-test-acc "
                         f"-t 00:03:00 -o /dev/null {' '.join(d)} --wrap='sleep 5' 2>&1")
            ids[i] = out.strip().splitlines()[-1].split(";")[0]
            assert ids[i].isdigit(), out
        for i, (d, cores) in enumerate(ACC_MEMORY_CASES):
            r = ok("job_details", {"job_id": ids[i]})
            assert r["cluster"] == "arf-acc"
            j = r["jobs"][0]
            got = int(j["NumTasks"]) * int(j["CPUs/Task"])
            assert got == (cores or 16), (d, got)
            lint = rules.check_script(job(*d, "-t 00:03:00"))
            assert lint["cpus_per_node_after_memory"] == cores, d
        mine = {(j["cluster"], j["job_id"]) for j in ok("my_jobs")["jobs"]}
        assert {("arf-acc", ids[0]), ("arf-acc", ids[1])} <= mine
        w = ok("why_pending", {"job_id": ids[0]})
        assert w["jobs"][0]["cluster"] == "arf-acc" and w["jobs"][0]["reason"] == "JobHeldUser"
    finally:
        if ids:
            sh_acc("scancel " + " ".join(ids.values()) + " 2>/dev/null; true")


@needs_jobs
@needs_acc
def test_acc_submit_and_cancel_through_the_tools(test_dir, tmp_path, monkeypatch):
    (tmp_path / "config.toml").write_text(
        '[submit]\npartitions = ["kolyoz-cuda"]\nmax_time = "00:05:00"\nmax_cores = 16\n'
        'max_gpus = 1\n')
    monkeypatch.setenv("TRUBA_MCP_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(server, "_session_submits", 0)
    script = ("#!/bin/bash\n#SBATCH -p kolyoz-cuda\n#SBATCH -J mcp-test-submit\n#SBATCH -N 1\n"
              "#SBATCH -n 1\n#SBATCH -c 16\n#SBATCH --gres=gpu:1\n#SBATCH -t 00:02:00\n"
              "#SBATCH --hold\nnvidia-smi -L\n")
    server.enable_submit_tools()
    try:
        r = ok("submit_job", {"script": script, "workdir": f"{test_dir}/submit-acc"})
        assert r["submitted"] and r["cluster"] == "arf-acc", r
        job_id = r["job_id"]
        try:
            assert sh_acc(f"squeue -h -j {job_id} -o '%P %r'").split() == [
                "kolyoz-cuda", "JobHeldUser"]
            c = ok("cancel_job", {"job_id": job_id})
        finally:
            sh_acc(f"squeue -h -j {job_id} -o %i | grep -q . && scancel {job_id}; true")
        assert c["cancelled"] and c["cluster"] == "arf-acc"
    finally:
        server.disable_submit_tools()


# --- is a GPU job using its GPU? (real jobs; an idle GPU on purpose) ------------------

@needs_jobs
@pytest.mark.parametrize("partition, cores", [("kolyoz-cuda", 16), ("akya-cuda", 10)])
def test_idle_gpu_is_reported_while_running_and_after(partition, cores, test_dir, tmp_path,
                                                      monkeypatch):
    if partition == "kolyoz-cuda" and not os.environ.get("TRUBA_ACC_HOST"):
        pytest.skip("needs TRUBA_ACC_HOST")
    (tmp_path / "config.toml").write_text(
        f'[submit]\npartitions = ["{partition}"]\nmax_time = "00:05:00"\nmax_cores = {cores}\n'
        'max_gpus = 1\n')
    monkeypatch.setenv("TRUBA_MCP_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(server, "_session_submits", 0)
    nodes = "#SBATCH -N 1\n"
    script = (f"#!/bin/bash\n#SBATCH -p {partition}\n#SBATCH -J mcp-test-gpu-idle\n{nodes}"
              f"#SBATCH -n 1\n#SBATCH -c {cores}\n#SBATCH --gres=gpu:1\n#SBATCH -t 00:04:00\n"
              "#SBATCH -o idle-%j.out\necho start\nsleep 100\necho end\n")
    server.enable_submit_tools()
    try:
        r = ok("submit_job", {"script": script, "workdir": f"{test_dir}/gpu-idle"})
        assert not r["submitted"] and r["check"]["resource_use"], r
        r = ok("submit_job", {"script": script, "workdir": f"{test_dir}/gpu-idle",
                              "acknowledge_warnings": True})
        assert r["submitted"] and "gpu_use_log" in r, r
        job_id, workdir, c = r["job_id"], r["workdir"], r["cluster"]
        run = sh_acc if c == "arf-acc" else sh
        try:
            for _ in range(30):
                state = run(f"squeue -h -j {job_id} -o %T").strip()
                if state != "PENDING":
                    break
                time.sleep(10)
            if state == "PENDING":
                pytest.skip(f"{partition}: the test job did not start in 5 minutes")
            time.sleep(15)
            u = ok("job_usage", {"job_id": job_id, "cluster": c})
            assert u["state"] == "RUNNING" and u["gpus"] == 1, u
            assert u["gpu_now"] and u["gpu_now"][0]["memory_used_mb"] < 100, u
            assert any("no program has memory on it" in w for w in u["warnings"]), u
            for _ in range(30):
                if not run(f"squeue -h -j {job_id} -o %T").strip():
                    break
                time.sleep(10)
        finally:
            run(f"squeue -h -j {job_id} -o %i | grep -q . && scancel {job_id}; true")
        out = run(f"cat {workdir}/idle-{job_id}.out")
        assert "start" in out and "end" in out and "nothing ran on it" in out, out
        u = ok("job_usage", {"job_id": job_id, "cluster": c})
        assert u["gpu_log"]["gpus"][0]["looks"] >= 3, u
        assert any("did not use its GPU" in w for w in u["warnings"]), u
    finally:
        server.disable_submit_tools()


# --- a short test run before a large job: TRUBA accepts the one suggested ---------------

LARGE = {
    "orfoz": job("-p orfoz", "-N 2", "--ntasks-per-node=112", "-t 3-00:00:00", "--qos=normal"),
    "hamsi": job("-p hamsi", "-N 1", "--ntasks-per-node=56", "-t 1-00:00:00", "--qos=normal"),
    "barbun": job("-p barbun", "-N 1", "--ntasks-per-node=40", "-t 2-00:00:00", "--qos=normal"),
    "akya-cuda": job("-p akya-cuda", "-N 1", "--ntasks-per-node=10", "--gres=gpu:1",
                     "-t 2-00:00:00", "--qos=normal"),
    "barbun-cuda": job("-p barbun-cuda", "-N 1", "--ntasks-per-node=20", "--gres=gpu:1",
                       "-t 2-00:00:00", "--qos=normal"),
}


@pytest.mark.parametrize("partition", sorted(LARGE))
def test_the_suggested_test_run_is_accepted(partition):
    big = ok("check_job_script", {"script": LARGE[partition]})
    assert big["accepted"], big
    test = big["test_first"]["options"]
    assert test == {"partition": "debug", "constraint": partition, "time": "00:15:00"}
    small = ok("check_job_script", {"script": LARGE[partition], "options": test})
    assert small["accepted"] and small["problems"] == [], small
    assert small["estimate"]["partition"] == "debug" and "test_first" not in small


@needs_acc
def test_the_suggested_kolyoz_test_run_is_accepted():
    script = job("-p kolyoz-cuda", "-N 1", "--ntasks-per-node=16", "--gres=gpu:1",
                 "-t 2-00:00:00", "--qos=normal")
    big = ok("check_job_script", {"script": script})
    assert big["accepted"] and big["test_first"]["options"] == {"time": "00:15:00"}, big
    small = ok("check_job_script", {"script": script, "options": big["test_first"]["options"]})
    assert small["accepted"] and "test_first" not in small, small
