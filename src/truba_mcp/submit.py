"""Limits for the opt-in submit_job and cancel_job tools, and their local log.

The tools exist only when the user sets TRUBA_ALLOW_SUBMIT=1 for the server.
What they may do is set in the [submit] table of a TOML file the user keeps
(TRUBA_MCP_CONFIG, default ~/.config/truba-mcp/config.toml); without one, the
defaults below allow only small, short jobs on debug. Every submit is checked
first, as check_job_script does, and refused on any problem. Each submit and
cancel is written to a local log the user can read.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import tomllib
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from . import rules

ENABLE_VAR = "TRUBA_ALLOW_SUBMIT"

EXAMPLE = """\
# truba-mcp: what the submit_job and cancel_job tools may do.
# They exist only when the server runs with TRUBA_ALLOW_SUBMIT=1.
[submit]
partitions = ["debug"]          # e.g. ["debug", "hamsi", "orfoz", "kolyoz-cuda"]
max_nodes = 1
max_cores = 56                  # per job, all nodes together
max_gpus = 0                    # per job, all nodes together
max_time = "00:30:00"           # longest time limit a job may ask for
max_jobs_per_session = 3        # submits while one MCP session runs
max_jobs_in_queue = 10          # refuse when you already have this many queued
qos = ["normal"]                # QOS a job may name; the first is used by default
cancel = "submitted-here"       # or "own": any of your jobs
log_gpu_use = true              # add lines to GPU jobs that log GPU use (job_usage reads it)
"""


@dataclass
class Limits:
    partitions: list[str] = field(default_factory=lambda: ["debug"])
    max_nodes: int = 1
    max_cores: int = 56
    max_gpus: int = 0
    max_time: str = "00:30:00"
    max_jobs_per_session: int = 3
    max_jobs_in_queue: int = 10
    qos: list[str] = field(default_factory=lambda: ["normal"])
    cancel: str = "submitted-here"
    log_gpu_use: bool = True

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def enabled() -> bool:
    return os.environ.get(ENABLE_VAR, "").strip().lower() in ("1", "true", "yes")


def config_path() -> Path:
    if os.environ.get("TRUBA_MCP_CONFIG"):
        return Path(os.environ["TRUBA_MCP_CONFIG"]).expanduser()
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "truba-mcp" / "config.toml"


def state_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "truba-mcp"
    return Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "truba-mcp"


def log_path() -> Path:
    return state_dir() / "submit-log.jsonl"


def load_limits(path: Path | None = None) -> Limits:
    """The user's limits; a missing file gives the defaults. Unknown keys and
    wrong types are errors, so a typo never widens what is allowed."""
    path = path or config_path()
    if not path.exists():
        return Limits()
    data = tomllib.loads(path.read_text(encoding="utf-8")).get("submit", {})
    lim = Limits()
    for key, value in data.items():
        if key not in lim.__dataclass_fields__:
            raise ValueError(f"{path}: unknown setting submit.{key}")
        want = type(getattr(lim, key))
        if want is int and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
            raise ValueError(f"{path}: submit.{key} must be a whole number")
        if want is list and not (isinstance(value, list) and all(isinstance(v, str) for v in value)):
            raise ValueError(f"{path}: submit.{key} must be a list of names")
        if want is bool and not isinstance(value, bool):
            raise ValueError(f"{path}: submit.{key} must be true or false")
        if want is str and not isinstance(value, str):
            raise ValueError(f"{path}: submit.{key} must be text")
        setattr(lim, key, value)
    if rules.walltime_seconds(lim.max_time) is None:
        raise ValueError(f"{path}: submit.max_time is not a time such as 04:00:00")
    if lim.cancel not in ("submitted-here", "own"):
        raise ValueError(f'{path}: submit.cancel must be "submitted-here" or "own"')
    if not lim.qos:
        raise ValueError(f"{path}: submit.qos needs at least one QOS")
    return lim


def array_size(spec: str) -> int | None:
    """Number of tasks in an --array value such as 0-9, 1,3,5, 1-10:2 or 0-99%10."""
    spec = spec.split("%", 1)[0].strip()
    if not spec:
        return None
    total = 0
    for part in spec.split(","):
        m = re.fullmatch(r"(\d+)(?:-(\d+)(?::(\d+))?)?", part.strip())
        if not m:
            return None
        lo = int(m.group(1))
        hi = int(m.group(2)) if m.group(2) else lo
        step = int(m.group(3)) if m.group(3) else 1
        if hi < lo or step < 1:
            return None
        total += (hi - lo) // step + 1
    return total


def node_count(directives: dict[str, str], cores: int, partition: str) -> int:
    nodes = directives.get("nodes", "")
    m = re.fullmatch(r"(\d+)(?:-(\d+))?", nodes)
    if m:
        return int(m.group(2) or m.group(1))
    per_node = rules.NODE_CORES.get(partition)
    return max(1, math.ceil(cores / per_node)) if per_node else 1


def over_limits(lim: Limits, check: dict[str, Any], used_this_session: int) -> tuple[list[str], dict[str, Any]]:
    """Reasons the checked job may not be submitted under the user's limits,
    and what the job asks for. check is check_job_script's result."""
    d = check["request"]["options"]
    est = check.get("estimate", {})
    partition = est.get("partition") or (d.get("partition") or rules.DEFAULT_PARTITION)
    cpn = check["request"].get("cpus_per_node") or 1
    after = check["request"].get("cpus_per_node_after_memory") or cpn
    nodes = node_count(d, int(est.get("cpus") or cpn), partition)
    cores = max(int(est.get("cpus") or 0), after * nodes)
    gpus = (check["request"].get("gpus_per_node") or 0) * nodes
    secs = rules.walltime_seconds(d.get("time", ""))
    tasks = 1
    reasons = []
    if "array" in d:
        n = array_size(d["array"])
        if n is None:
            reasons.append(f"Could not count the tasks of --array={d['array']}.")
        else:
            tasks = n
    if partition not in lim.partitions:
        reasons.append(f"Partition {partition} is not in the allowed partitions "
                       f"({', '.join(lim.partitions)}).")
    if nodes > lim.max_nodes:
        reasons.append(f"{nodes} nodes; at most {lim.max_nodes} allowed.")
    if cores > lim.max_cores:
        reasons.append(f"{cores} cores; at most {lim.max_cores} allowed.")
    if gpus > lim.max_gpus:
        reasons.append(f"{gpus} GPUs; at most {lim.max_gpus} allowed.")
    if secs is None:
        reasons.append("No time limit (-t/--time): give one.")
    elif secs > (rules.walltime_seconds(lim.max_time) or 0):
        reasons.append(f"Time limit {d['time']}; at most {lim.max_time} allowed.")
    qos = d.get("qos")
    if qos and qos not in lim.qos:
        reasons.append(f"QOS {qos} is not in the allowed QOS ({', '.join(lim.qos)}).")
    left = lim.max_jobs_per_session - used_this_session
    if tasks > left:
        reasons.append(f"{tasks} job(s) would exceed this session's limit: {left} of "
                       f"{lim.max_jobs_per_session} left.")
    request = {"partition": partition, "nodes": nodes, "cores": cores, "gpus": gpus,
               "time": d.get("time", ""), "qos": qos or lim.qos[0], "jobs": tasks}
    return reasons, request


def write_log(entry: dict[str, Any], path: Path | None = None) -> None:
    path = path or log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"time": datetime.now().isoformat(timespec="seconds"), **entry}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_log(path: Path | None = None) -> list[dict[str, Any]]:
    path = path or log_path()
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def find_submission(job_id: str, hosts: dict[str, str],
                    path: Path | None = None) -> str | None:
    """The cluster this tool submitted job_id to, per the local log, among the
    SSH destinations in hosts (destination -> cluster); None if it did not."""
    for e in reversed(read_log(path)):
        if (e.get("action") == "submit" and str(e.get("job_id")) == job_id
                and e.get("host") in hosts):
            return e.get("cluster") or hosts[e["host"]]
    return None


# On TRUBA a waiting job's priority grows with the time it has been able to
# start (AccrueTime): PriorityWeightAge 1000, reached after PriorityMaxAge 14
# days; fair share has no weight (scontrol show config, 2026-12-25). Within one
# partition and QOS, age and job size are all that order the queue, so a job
# cancelled and submitted again starts from the back.
LONG_WAIT_S = 86400
PRIORITY_MAX_AGE_DAYS = 14
# Reasons of jobs that cannot start as they are: cancelling them loses nothing.
NEVER_STARTS = ("JobHeld", "DependencyNeverSatisfied", "PartitionTimeLimit",
                "PartitionNodeLimit", "BadConstraints", "launch failed requeued held")


def _when(text: str) -> datetime | None:
    try:
        return datetime.fromisoformat(text.strip())
    except ValueError:
        return None


def long_wait(job: dict[str, str], now: str) -> str | None:
    """Why cancelling this waiting job (scontrol show job -o, as key=value)
    would throw away a long wait, or None when it would not."""
    from .failures import span
    if job.get("JobState") != "PENDING":
        return None
    reason = job.get("Reason", "")
    if any(reason.startswith(r) for r in NEVER_STARTS):
        return None
    since = _when(job.get("AccrueTime", "")) or _when(job.get("EligibleTime", ""))
    now_t = _when(now)
    if since is None or now_t is None:
        return None
    waited = (now_t - since).total_seconds()
    if waited < LONG_WAIT_S:
        return None
    share = min(waited / (PRIORITY_MAX_AGE_DAYS * 86400), 1.0)
    job_id = job.get("JobId", "")
    return (f"Not cancelled: job {job_id} has waited {span(waited)} in the queue (since "
            f"{since:%Y-%m-%d %H:%M}). On TRUBA a waiting job's priority grows with that "
            f"time, up to {PRIORITY_MAX_AGE_DAYS} days; this one has {share:.0%} of it, and "
            f"the same job submitted again starts from zero. To give it a shorter time "
            f"limit, scontrol update JobId={job_id} TimeLimit=HH:MM:SS keeps its place. "
            f"Tell the user, and call cancel_job again with confirm_long_wait=true only if "
            f"they still want it cancelled.")
