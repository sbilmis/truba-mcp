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

# sacct -P fields, in this order (no -X: steps carry MaxRSS).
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
            jobs[key] = {"cluster": r.get("cluster", ""), "job_id": base,
                         "gpus": tres(r["alloc_tres"], "gres/gpu"),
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
            notes.append(f"its {j['cores']} cores were busy {cpu_eff:.0%} of the time: ask "
                         "for fewer, or run several tasks at once (job array, GREASY)")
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
            row["gpus"] = int(j["gpus"]) if j["gpus"].isdigit() else j["gpus"]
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
