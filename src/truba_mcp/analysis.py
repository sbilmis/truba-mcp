"""Summaries of the user's own finished jobs, from sacct rows.

Only the user's own jobs: TRUBA hides other users' jobs (PrivateData), so
waiting times here are what this user saw, not the whole cluster's. How busy
GPUs were is not recorded (ARF does not even record how many a job had; ARF-ACC
does), so efficiency is about cores and memory. Rows may carry a "cluster" key:
job IDs are only unique within one cluster.
"""

from __future__ import annotations

import re
import statistics
from datetime import datetime
from typing import Any

from . import rules

# sacct -P fields, in this order (no -X: steps carry MaxRSS).
USAGE_FIELDS = ["job_id", "job_id_raw", "name", "state", "partition", "alloc_cpus",
                "elapsed_s", "total_cpu", "alloc_tres", "nodes", "node_list", "workdir",
                "start"]
EFF_FIELDS = ["job_id", "name", "partition", "state", "alloc_cpus", "elapsed_s", "total_cpu",
              "timelimit_min", "alloc_tres", "max_rss", "nodes", "start"]
WAIT_FIELDS = ["job_id", "partition", "state", "alloc_cpus", "nodes", "timelimit_min",
               "eligible", "start"]

LOW_CPU = 0.5          # below this, cores sit idle
SHORT_USE = 0.25       # used less than this share of the time limit
HOUR = 3600
# Open OnDemand sessions are named sys/dashboard/...; srun --pty shells by the shell.
INTERACTIVE_NAMES = ("bash", "sh", "zsh", "interactive")


def interactive(name: str) -> bool:
    return name.startswith("sys/dashboard") or name in INTERACTIVE_NAMES


def cpu_seconds(text: str) -> float:
    """sacct TotalCPU: MM:SS.mmm, HH:MM:SS(.mmm) or D-HH:MM:SS -> seconds."""
    text = text.strip()
    if not text:
        return 0.0
    days = 0
    if "-" in text:
        d, text = text.split("-", 1)
        days = int(d)
    parts = [float(p) for p in text.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    h, m, s = parts[-3:]
    return days * 86400 + h * 3600 + m * 60 + s


def size_mb(text: str) -> float | None:
    """sacct sizes such as 428K, 1.5G, 2000M -> MB."""
    m = re.fullmatch(r"([\d.]+)([KMGTP]?)", text.strip().upper())
    if not m:
        return None
    n = float(m.group(1))
    return n * {"": 1 / 1024 / 1024, "K": 1 / 1024, "M": 1, "G": 1024, "T": 1024 ** 2,
                "P": 1024 ** 3}[m.group(2)]


def tres(text: str, key: str) -> str:
    for item in text.split(","):
        k, _, v = item.partition("=")
        if k == key:
            return v
    return ""


def gpu_count(partition: str, cores: int, alloc_tres: str) -> tuple[int | None, bool]:
    """GPUs a job was given, and whether that is worked out rather than recorded.
    ARF-ACC records them (gres/gpu). ARF does not, but on its GPU partitions
    TRUBA requires a fixed number of cores per GPU, so the cores tell (unless
    extra memory raised them). None: not a GPU partition, or not known."""
    recorded = tres(alloc_tres, "gres/gpu")
    if recorded.isdigit():
        return int(recorded), False
    per = rules.CPUS_PER_GPU.get(partition)
    if per and cores >= per:
        return cores // per, True
    return None, False


def _when(text: str) -> datetime | None:
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _hours(seconds: float) -> str:
    return f"{seconds / HOUR:.1f}"


def efficiency(rows: list[dict[str, str]]) -> dict[str, Any]:
    """Per-job CPU and time use, worst first, with advice."""
    jobs: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        base, _, step = r["job_id"].partition(".")
        key = (r.get("cluster", ""), base)
        if not step:
            if r["start"] in ("", "None", "Unknown") or not r["elapsed_s"].isdigit():
                continue
            cores = int(r["alloc_cpus"] or 0)
            elapsed = int(r["elapsed_s"])
            if cores == 0 or elapsed == 0:
                continue
            gpus, _ = gpu_count(r["partition"], cores, r["alloc_tres"])
            jobs[key] = {"cluster": r.get("cluster", ""), "job_id": base,
                         "gpus": gpus,
                         "name": r["name"], "partition": r["partition"],
                          "state": r["state"].split()[0], "cores": cores,
                          "elapsed_s": elapsed, "cpu_s": cpu_seconds(r["total_cpu"]),
                          "limit_s": int(r["timelimit_min"]) * 60
                          if r["timelimit_min"].isdigit() else None,
                          "mem_mb": size_mb(tres(r["alloc_tres"], "mem")) or None,
                          "nodes": int(r["nodes"] or 1), "peak_mb": 0.0}
        elif key in jobs:
            peak = size_mb(r["max_rss"]) if r["max_rss"] else None
            if peak:
                jobs[key]["peak_mb"] = max(jobs[key]["peak_mb"], peak)

    out = []
    for j in jobs.values():
        core_s = j["cores"] * j["elapsed_s"]
        cpu_eff = min(j["cpu_s"] / core_s, 1.0) if core_s else 0.0
        notes = []
        if interactive(j["name"]):
            if cpu_eff < LOW_CPU and core_s >= HOUR:
                notes.append(f"an interactive session (Open OnDemand or srun) that kept "
                             f"{j['cores']} cores but used {cpu_eff:.0%} of them: the cores "
                             "stay reserved while you read or type, so ask for only what "
                             "the session needs and end it when you are done")
        elif j["state"] == "TIMEOUT":
            notes.append("hit its time limit: checkpoint and continue in a new job, or "
                         "give it more time (at most 3 days)")
        elif j["state"] == "OUT_OF_MEMORY":
            notes.append("ran out of memory: memory comes with cores, so ask for more cores "
                         "(or use smp)")
        if not interactive(j["name"]) and cpu_eff < LOW_CPU and j["elapsed_s"] >= 600:
            if j["gpus"]:
                notes.append(f"a GPU job: its {j['cores']} cores come with its GPU(s), so "
                             f"their low use ({cpu_eff:.0%}) is expected. How busy the GPUs "
                             f"were is not recorded: job_usage {j['job_id']} shows it if the "
                             "job logged GPU use")
            else:
                notes.append(f"its {j['cores']} cores were busy {cpu_eff:.0%} of the time: "
                             "ask for fewer, or run several tasks at once (job array, GREASY)")
        if (j["limit_s"] and j["state"] == "COMPLETED" and j["limit_s"] > HOUR
                and j["elapsed_s"] < SHORT_USE * j["limit_s"]):
            notes.append(f"used {j['elapsed_s'] / j['limit_s']:.0%} of its time limit: a "
                         "shorter limit often starts sooner")
        row = {"job_id": j["job_id"], "name": j["name"], "partition": j["partition"],
               "state": j["state"], "interactive": interactive(j["name"]),
               "cores": j["cores"],
               "elapsed_h": round(j["elapsed_s"] / HOUR, 2),
               "core_hours": round(core_s / HOUR, 2),
               "cpu_efficiency": round(cpu_eff, 3),
               "peak_memory_one_task_mb": round(j["peak_mb"]) if j["peak_mb"] else None,
               "memory_reserved_per_node_mb": round(j["mem_mb"] / j["nodes"])
               if j["mem_mb"] else None,
               "advice": notes}
        if j["cluster"]:
            row = {"cluster": j["cluster"], **row}
        if j["gpus"]:
            row["gpus"] = j["gpus"]
        out.append(row)
    out.sort(key=lambda x: (-(1 - x["cpu_efficiency"]) * x["core_hours"], x["job_id"]))
    total = sum(x["core_hours"] for x in out)
    idle = sum((1 - x["cpu_efficiency"]) * x["core_hours"] for x in out)
    effs = [x["cpu_efficiency"] for x in out]
    summary: dict[str, Any] = {
        "jobs": len(out), "core_hours_used": round(total, 1),
        "core_hours_idle": round(idle, 1),
        "median_cpu_efficiency": round(statistics.median(effs), 3) if effs else None,
        "jobs_with_advice": sum(1 for x in out if x["advice"]),
    }
    if out and idle > 0.3 * total and total >= 1:
        summary["advice"] = (f"About {_hours(idle * HOUR)} of {_hours(total * HOUR)} core-hours "
                             "were reserved but idle. TRUBA watches this; the jobs with the "
                             "most idle core-hours come first below.")
    return {"summary": summary, "jobs": out}


def waits(rows: list[dict[str, str]]) -> dict[str, Any]:
    """How long the user's jobs waited from eligible to start, by partition and
    by time limit (short limits fit into gaps sooner)."""
    groups: dict[tuple[str, str], list[float]] = {}
    for r in rows:
        eligible, start = _when(r["eligible"]), _when(r["start"])
        if not eligible or not start or start < eligible:
            continue
        limit = int(r["timelimit_min"]) if r["timelimit_min"].isdigit() else None
        kind = ("time limit up to 1 hour" if limit is not None and limit <= 60
                else "time limit over 1 hour")
        groups.setdefault((r.get("cluster", ""), r["partition"], kind), []).append(
            (start - eligible).total_seconds())
    out = []
    for (cluster, part, kind), secs in sorted(groups.items()):
        secs.sort()
        out.append({**({"cluster": cluster} if cluster else {}),
                    "partition": part, "jobs": kind, "count": len(secs),
                    "median_wait": _span(statistics.median(secs)),
                    "longest_wait": _span(secs[-1]), "shortest_wait": _span(secs[0])})
    return {"waits": out,
            "note": ("Your own jobs only (TRUBA does not show other users' jobs). The wait is "
                     "from when a job could start (after holds and --begin) to its start. "
                     "Slurm's own estimates (check_job_script) are often much longer than "
                     "this for small, short jobs.")}


def _span(seconds: float) -> str:
    s = int(seconds)
    if s < 120:
        return f"{s} s"
    if s < 2 * HOUR:
        return f"{s // 60} min"
    if s < 2 * 86400:
        return f"{s / HOUR:.1f} h"
    return f"{s / 86400:.1f} days"


# --- one job: is it using what it reserved? ---------------------------------------

IDLE_GPU = 10          # % busy, on average, below which a GPU sat mostly idle
NO_GPU_MEMORY_MB = 100 # memory on a GPU below this: no program has it open


def _gpu_rows(text: str, fields: list[str]) -> list[dict[str, Any]]:
    rows = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != len(fields):
            continue
        row: dict[str, Any] = dict(zip(fields, parts))
        for k in ("busy_percent", "memory_used_mb", "memory_total_mb"):
            row[k] = float(row[k]) if re.fullmatch(r"[\d.]+", row[k]) else None
        rows.append(row)
    return rows


def usage(acct: list[dict[str, str]], squeue: str, sstat: str, gpu_now: str,
          gpu_log: str, log_file: str) -> dict[str, Any]:
    """How much of what one job reserved it uses or used.

    acct: sacct rows (allocation first, then steps); squeue: "STATE|TRES per
    node|NODES" when it is queued; sstat: "STEP\tTRESUsageInTot" lines of a
    running job; gpu_now: "node, index, busy, used MiB, total MiB" lines from
    nvidia-smi run inside the job; gpu_log: the summary of its GPU log
    ("first\tlast" then "index\tlooks\taverage\tmax MiB\ttotal MiB\tidle looks").
    """
    job = acct[0]
    state = job["state"].split()[0]
    q_state, _, rest = squeue.partition("|")
    per_node, _, nodes_now = rest.partition("|")
    out: dict[str, Any] = {"job_id": job["job_id"], "name": job["name"], "state": state,
                           "partition": job["partition"], "cores": int(job["alloc_cpus"] or 0)}
    warnings: list[str] = []
    notes: list[str] = []
    elapsed = int(job["elapsed_s"]) if job["elapsed_s"].isdigit() else 0
    out["elapsed"] = _span(elapsed) if elapsed else "0 s"
    if state == "PENDING" or job["start"] in ("", "None", "Unknown"):
        out["note"] = "The job has not started; nothing to measure yet."
        return out

    # GPUs given: ARF-ACC records them; on ARF, squeue shows them while the job
    # is queued, and after that its cores tell (fixed cores per GPU).
    nodes = int(job["nodes"] or 1)
    gpus, worked_out = gpu_count(job["partition"], out["cores"], job["alloc_tres"])
    m = re.search(r"gpu(?::[\w]+)?:(\d+)", per_node)
    if m:
        out["gpus"] = int(m.group(1)) * int(nodes_now or nodes)
    elif gpus:
        out["gpus"] = gpus
        if worked_out:
            out["gpus_from"] = (f"its cores: {job['partition']} gives each GPU "
                                f"{rules.CPUS_PER_GPU[job['partition']]} cores (ARF's "
                                "accounting does not record GPUs)")

    # Cores: CPU time over cores x elapsed. A running job's steps report through
    # sstat; finished steps through sacct.
    live = {}
    for line in sstat.splitlines():
        step, _, t = line.partition("\t")
        live[step.strip()] = cpu_seconds(tres(t, "cpu"))
    if state == "RUNNING":
        cpu_s = sum(max(cpu_seconds(r["total_cpu"]), live.get(r["job_id"], 0.0))
                    for r in acct[1:])
    else:
        cpu_s = cpu_seconds(job["total_cpu"])
    if out["cores"] and elapsed:
        eff = min(cpu_s / (out["cores"] * elapsed), 1.0)
        out["cpu_busy_percent"] = round(100 * eff)
        if eff < LOW_CPU and elapsed >= 600:
            if out.get("gpus"):
                notes.append(f"Its {out['cores']} cores were busy {eff:.0%} of the time. On GPU "
                             "partitions cores come with each GPU, so for a GPU job this "
                             "matters less than the GPUs' use.")
            else:
                warnings.append(f"Its {out['cores']} cores were busy {eff:.0%} of the time"
                                f"{' so far' if state == 'RUNNING' else ''}: most sat idle. "
                                "Ask for fewer, or start the tasks with srun or mpirun, or "
                                "run several jobs' work at once (job array, GNU parallel).")

    now = _gpu_rows(gpu_now, ["node", "gpu", "busy_percent", "memory_used_mb",
                              "memory_total_mb"])
    if now:
        out["gpu_now"] = now
        for g in now:
            where = f"GPU {g['gpu']} on {g['node']}"
            if g["memory_used_mb"] is not None and g["memory_used_mb"] < NO_GPU_MEMORY_MB:
                warnings.append(f"{where}: no program has memory on it, so nothing runs on it "
                                "now. If it stays so, the job reserves a GPU it does not use.")
            elif g["busy_percent"] is not None and g["busy_percent"] < IDLE_GPU:
                notes.append(f"{where} was {g['busy_percent']:.0f}% busy at this look; "
                             "programs pause at times (reading data, writing results): "
                             "look again, or see the GPU log.")
    elif gpu_now.strip() and out.get("gpus"):
        notes.append("Could not look at the GPUs inside the job: " + gpu_now.strip()[:200])

    lines = [ln for ln in gpu_log.splitlines() if ln.strip()]
    if lines:
        first, _, last = lines[0].partition("\t")
        rows = [f for f in (ln.split("\t") for ln in lines[1:]) if len(f) == 6]
        out.setdefault("gpus", len(rows) * nodes)
        per_gpu = []
        for f in rows:
            looks = int(f[1])
            g = {"gpu": f[0], "looks": looks, "average_busy_percent": round(float(f[2])),
                 "memory_used_max_gb": round(float(f[3]) / 1024, 1),
                 "memory_total_gb": round(float(f[4]) / 1024),
                 "idle_share": round(int(f[5]) / looks, 2) if looks else None}
            per_gpu.append(g)
            if float(f[3]) < NO_GPU_MEMORY_MB:
                if out["gpus"] == 1:
                    warnings.append(f"No program had memory on the GPU in {looks} looks: the "
                                    "job did not use its GPU. If the program has no GPU "
                                    "support, run it on a CPU partition instead.")
                else:
                    warnings.append(f"GPU {g['gpu']}: no program had memory on it in {looks} "
                                    "looks - nothing ran on it. Ask for fewer GPUs, or tell "
                                    "the program to use all of them.")
            elif g["average_busy_percent"] < IDLE_GPU:
                warnings.append(f"GPU {g['gpu']} was busy {g['average_busy_percent']}% on "
                                f"average over {looks} looks: it sat mostly idle. Check that "
                                "the heavy part runs on the GPU, and that data loading keeps "
                                "up (more data-loader workers, data on local disk).")
        out["gpu_log"] = {"file": log_file, "from": first, "to": last, "every": "30 s",
                          "gpus": per_gpu}
        if nodes > 1:
            out["gpu_log"]["covers"] = "the job's first node only"
    elif log_file:
        notes.append(f"The GPU log {log_file} has no readings: nvidia-smi gave no use figures "
                     "(N/A). The GPU may be faulty; the job's output shows whether the "
                     "program could use it. Tell TRUBA support the node's name if so.")
    elif out.get("gpus") and state != "RUNNING":
        notes.append("How busy its GPUs were is not known: TRUBA's accounting does not record "
                     "GPU use. A job sent with submit_job logs it; for a script sent another "
                     "way, add the GPU logging lines (truba_guide section using-what-you-"
                     "reserve) after its #SBATCH lines.")
    out["warnings"] = warnings
    out["notes"] = notes
    return out
