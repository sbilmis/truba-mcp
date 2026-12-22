"""TRUBA-specific knowledge: job-script checks and what pending reasons mean.

Every rule here comes from the myquota tips or slurm_runbook's
TRUBA_cluster_reference.md, both checked on the cluster. The checks are a
first pass only: ``sbatch --test-only`` on the cluster is the authority, and
the server always runs it as well.
"""

from __future__ import annotations

import re

# When the rules below were last checked on TRUBA from a regular user account.
CHECKED = "2026-12-22"

# Cores per node TRUBA accepts (myquota tip; job_submit.lua enforces it).
CORES_PER_NODE = {"hamsi": {56}, "orfoz": {56, 112}, "barbun": {20, 40}}
# GPU partitions: TRUBA's submit check wants exactly this many cores per GPU on
# each node, and counts GPUs only from --gres=gpu:N or --gpus-per-node=N
# (--gpus and --gpus-per-task are refused as "no GPU request"). The GPUs have no
# type name: --gres=gpu:v100:1 matches no node. debug has akya and barbun-cuda
# nodes too, with no cores-per-GPU rule. All checked with sbatch --test-only on
# 2026-12-22.
CPUS_PER_GPU = {"akya-cuda": 10, "barbun-cuda": 20}
GPUS_PER_NODE = {"akya-cuda": 4, "barbun-cuda": 2}
MAX_GPUS_PER_NODE = max(GPUS_PER_NODE.values())
CPU_ONLY_PARTITIONS = {"hamsi", "orfoz", "barbun", "smp"}
OTHER_GPU_OPTIONS = ("gpus", "gpus-per-task", "gpus-per-socket")
# Cores and configured memory (MB) per node (sinfo; TRUBA_cluster_reference.md).
NODE_CORES = {"hamsi": 56, "orfoz": 112, "barbun": 40, "akya-cuda": 40,
              "barbun-cuda": 40, "smp": 224}
NODE_MEM_MB = {"hamsi": 191551, "orfoz": 256000, "barbun": 384000,
               "akya-cuda": 384000, "barbun-cuda": 384000, "smp": 4127980}
# The most memory a core gets (MaxMemPerCPU). A job asking for more per core is
# given more cores per task until it fits, after TRUBA's submit check, and is
# charged for them (seen with held jobs on 2026-12-22).
MAX_MEM_PER_CPU_MB = {"hamsi": 3401, "orfoz": 2170, "barbun": 9500, "smp": 17000,
                      "debug": 2170, "akya-cuda": 9500, "barbun-cuda": 9500}
MAX_WALLTIME_S = 3 * 86400
DEBUG_MAX_WALLTIME_S = 4 * 3600
ARF_ACC_PARTITIONS = {"kolyoz-cuda", "palamut-cuda"}
# TRUBA's submit check refuses jobs on these partitions without an exact node
# count (-N 1; a range such as 1-2 is refused too), even when the cores per node
# are right. Checked with sbatch --test-only on 2026-12-21; debug and smp do
# not need it.
NODES_REQUIRED = {"hamsi", "orfoz", "barbun", "akya-cuda", "barbun-cuda"}
# The partition a job without --partition goes to (sinfo marks it with *).
DEFAULT_PARTITION = "orfoz"

SHORT_OPTIONS = {
    "-p": "partition", "-N": "nodes", "-n": "ntasks", "-c": "cpus-per-task",
    "-t": "time", "-J": "job-name", "-A": "account", "-q": "qos", "-G": "gpus",
    "-o": "output", "-e": "error", "-w": "nodelist", "-x": "exclude",
    "-C": "constraint", "-D": "chdir", "-d": "dependency", "-a": "array",
}

# sbatch options the check_job_script tool may pass on the command line.
ALLOWED_OPTIONS = {
    "partition", "nodes", "ntasks", "ntasks-per-node", "cpus-per-task", "time",
    "mem", "mem-per-cpu", "gres", "gpus", "gpus-per-node", "qos", "account",
    "constraint", "exclude", "begin", "array", "exclusive",
}
OPTION_VALUE = re.compile(r"^[A-Za-z0-9_.,:=/+@%\[\]-]{0,128}$")


def parse_directives(script: str) -> dict[str, str]:
    """The #SBATCH options of a script, by long name. Later lines win.

    sbatch stops reading #SBATCH lines at the first command, and so does this.
    """
    opts: dict[str, str] = {}
    for i, raw in enumerate(script.splitlines()):
        line = raw.strip()
        if i == 0 and line.startswith("#!"):
            continue
        if not line:
            continue
        if not line.startswith("#"):
            break
        if not line.startswith("#SBATCH"):
            continue
        body = line[len("#SBATCH"):].split(" #", 1)[0].strip()
        tokens = body.split()
        j = 0
        while j < len(tokens):
            tok = tokens[j]
            if tok.startswith("--"):
                name, eq, value = tok[2:].partition("=")
                if not eq and j + 1 < len(tokens) and not tokens[j + 1].startswith("-"):
                    value = tokens[j + 1]
                    j += 1
                opts[name] = value
            elif tok[:2] in SHORT_OPTIONS:
                name = SHORT_OPTIONS[tok[:2]]
                value = tok[2:].lstrip("=")
                if not value and j + 1 < len(tokens):
                    value = tokens[j + 1]
                    j += 1
                opts[name] = value
            j += 1
    return opts


def walltime_seconds(t: str) -> int | None:
    """Slurm time -> seconds: MM, MM:SS, HH:MM:SS, D-HH, D-HH:MM, D-HH:MM:SS."""
    t = t.strip()
    if t.lower() in ("", "unlimited", "infinite"):
        return None
    try:
        days = 0
        if "-" in t:
            d, rest = t.split("-", 1)
            days = int(d)
            parts = [int(x) for x in rest.split(":")]
            parts += [0] * (3 - len(parts))  # D-HH -> HH:00:00
            h, m, s = parts[:3]
        else:
            parts = [int(x) for x in t.split(":")]
            if len(parts) == 3:
                h, m, s = parts
            elif len(parts) == 2:
                h, (m, s) = 0, parts
            else:
                h, m, s = 0, parts[0], 0
        return ((days * 24 + h) * 60 + m) * 60 + s
    except ValueError:
        return None


def memory_mb(value: str) -> int | None:
    """--mem value -> MB (Slurm's default unit is MB)."""
    m = re.fullmatch(r"(\d+)([KMGT]?)B?", value.strip().upper())
    if not m:
        return None
    n, unit = int(m.group(1)), m.group(2) or "M"
    return {"K": n // 1024, "M": n, "G": n * 1024, "T": n * 1024 * 1024}[unit]


def gres_gpu(opts: dict[str, str]) -> str | None:
    """The gpu item of --gres, e.g. gpu:2 or gpu:v100:1."""
    for item in opts.get("gres", "").split(","):
        if item == "gpu" or item.startswith("gpu:"):
            return item
    return None


def gpu_count(opts: dict[str, str]) -> int | None:
    """GPUs per node from --gres=gpu[:type]:N or --gpus-per-node, the two forms
    TRUBA's submit check counts."""
    if "gpus-per-node" in opts:
        m = re.search(r"(\d+)$", opts["gpus-per-node"])
        return int(m.group(1)) if m else None
    item = gres_gpu(opts)
    if item is None:
        return None
    m = re.search(r":(\d+)$", item)
    return int(m.group(1)) if m else 1


def _int(value: str | None) -> int | None:
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def cpus_per_node(opts: dict[str, str]) -> int | None:
    """Cores per node as TRUBA's submit check counts them: tasks times
    --cpus-per-task. Nothing given means Slurm's default, one core, even with
    --exclusive; --cpus-per-gpu is not counted."""
    if not {"ntasks", "ntasks-per-node", "cpus-per-task"} & set(opts):
        return 1
    cpt = _int(opts.get("cpus-per-task")) or 1
    tpn = _int(opts.get("ntasks-per-node"))
    if tpn is not None:
        return tpn * cpt
    n = _int(opts.get("ntasks"))
    nodes = _int((opts.get("nodes") or "1").split("-")[0])
    if n is not None and nodes and n % nodes == 0:
        return n // nodes * cpt
    if n is None and tpn is None and "cpus-per-task" in opts:
        return cpt
    return None


def cores_after_memory(opts: dict[str, str], partition: str | None,
                       cpn: int | None) -> int | None:
    """Cores per node Slurm gives when the memory asked for is more than the
    partition's MaxMemPerCPU allows; None when it leaves the request alone.

    --mem: cores per task go up to ceil(ceil(mem / max) / tasks per node).
    --mem-per-cpu: cores per task are multiplied by ceil(per-core / max).
    """
    limit = MAX_MEM_PER_CPU_MB.get(partition or "")
    if not limit or not cpn:
        return None
    cpt = _int(opts.get("cpus-per-task")) or 1
    tasks = max(1, cpn // cpt)
    if "mem" in opts:
        mem = memory_mb(opts["mem"])
        if not mem:          # unreadable, or --mem=0: all of the node's memory
            return None
        need = -(-mem // limit)
        if need <= cpn:
            return None
        return tasks * max(cpt, -(-need // tasks))
    if "mem-per-cpu" in opts:
        per = memory_mb(opts["mem-per-cpu"])
        if not per or per <= limit:
            return None
        return cpn * -(-per // limit)
    return None


def check_script(script: str, extra: dict[str, str] | None = None) -> dict:
    """First-pass check of a job script against TRUBA's rules."""
    opts = parse_directives(script)
    opts.update(extra or {})
    problems: list[str] = []   # sbatch will reject it, or it can never run
    warnings: list[str] = []   # it runs, but probably not as intended
    notes: list[str] = []

    if not script.lstrip().startswith("#!"):
        problems.append("The first line must be an interpreter line such as #!/bin/bash; "
                        "without it sbatch refuses the script.")

    part = opts.get("partition", "")
    parts = [p for p in part.split(",") if p]
    if not parts:
        warnings.append(f"No --partition: the job goes to the default partition, "
                        f"{DEFAULT_PARTITION}. Name one (for example hamsi, orfoz, barbun, "
                        "debug) so the request is explicit.")
        one: str | None = DEFAULT_PARTITION
    else:
        one = parts[0] if len(parts) == 1 else None

    if one in NODES_REQUIRED:
        nodes = opts.get("nodes", "")
        if not re.fullmatch(r"\d+", nodes):
            got = f"--nodes={nodes} is a range" if nodes else "no --nodes"
            problems.append(f"{one} needs an exact node count, such as --nodes=1 (-N 1): with "
                            f"{got}, TRUBA refuses the job even when the cores per node are "
                            "right.")

    if one in ARF_ACC_PARTITIONS:
        problems.append(f"{one} is on ARF-ACC, a separate cluster used from cuda-ui "
                        "(172.16.6.16) by projects with access to it. It does not appear "
                        "on arf-ui1 to arf-ui5.")

    cpn = cpus_per_node(opts)
    if one in CORES_PER_NODE and cpn is not None and cpn not in CORES_PER_NODE[one]:
        allowed = " or ".join(str(c) for c in sorted(CORES_PER_NODE[one]))
        problems.append(f"{one} accepts only {allowed} cores per node; this script asks for "
                        f"{cpn}. Single-core jobs and quick tests belong on the debug partition.")
    gpus = gpu_count(opts)
    other_gpu = [k for k in OTHER_GPU_OPTIONS if k in opts]
    item = gres_gpu(opts)
    if item and not re.fullmatch(r"gpu(:\d+)?", item):
        problems.append(f"TRUBA's GPUs have no type name, so --gres={item} matches no node. "
                        f"Write --gres=gpu:{gpus or 1}.")
    if "cpus-per-gpu" in opts:
        notes.append("TRUBA's submit check counts cores from --ntasks-per-node, --ntasks "
                     "and --cpus-per-task, not from --cpus-per-gpu.")
    if one in CPU_ONLY_PARTITIONS and (gpus is not None or other_gpu):
        problems.append(f"{one} has no GPUs. GPU jobs go to akya-cuda (10 cores per GPU) or "
                        "barbun-cuda (20 cores per GPU), or to debug for tests of up to "
                        "4 hours.")
    if one == "debug" and gpus is not None and gpus > MAX_GPUS_PER_NODE:
        problems.append(f"debug's GPU nodes have at most {MAX_GPUS_PER_NODE} GPUs each; "
                        f"{gpus} per node can never fit.")
    if one in CPUS_PER_GPU:
        if gpus is None and other_gpu:
            problems.append(f"TRUBA counts GPUs only from --gres=gpu:N or --gpus-per-node=N "
                            f"and refuses --{other_gpu[0]} on {one} as a job with no GPU "
                            f"request. Write --gres=gpu:N.")
        elif gpus is None:
            problems.append(f"{one} is a GPU partition but no GPU is requested "
                            "(--gres=gpu:N).")
        else:
            if gpus > GPUS_PER_NODE[one]:
                problems.append(f"{one} nodes have {GPUS_PER_NODE[one]} GPUs; --gres=gpu:N "
                                f"asks for N on each node, and {gpus} can never fit.")
            want = CPUS_PER_GPU[one] * gpus
            if cpn is not None and cpn != want:
                problems.append(f"{one} takes {CPUS_PER_GPU[one]} cores per GPU: {gpus} "
                                f"GPU(s) need exactly {want} cores per node, not {cpn}.")
    if cpn is None and one in CORES_PER_NODE:
        notes.append("Could not work out the cores per node from the script; "
                     "sbatch --test-only below has the final word.")

    t = opts.get("time")
    if t is None:
        warnings.append("No --time: the job gets the partition's default time limit. "
                        "Set it; shorter jobs can start sooner in backfill.")
    else:
        secs = walltime_seconds(t)
        if secs is None:
            warnings.append(f"Could not read --time={t}.")
        elif one == "debug" and secs > DEBUG_MAX_WALLTIME_S:
            problems.append(f"debug allows at most 4 hours; --time={t} is longer.")
        elif secs > MAX_WALLTIME_S:
            problems.append(f"--time={t} is over 3 days, the longest walltime on TRUBA, "
                            "and it is not extended. Write checkpoints and chain jobs with "
                            "--dependency=afterany:JOBID.")

    after = cores_after_memory(opts, one, cpn)
    if after is not None and cpn is not None:
        limit = MAX_MEM_PER_CPU_MB[one or ""]
        if one in NODE_CORES and after > NODE_CORES[one]:
            problems.append(f"{one} gives at most {limit} MB per core, so Slurm raises this "
                            f"job to {after} cores per node for the memory it asks for; a "
                            f"{one} node has {NODE_CORES[one]}, so it can never start. Ask "
                            f"for less memory, or use the smp partition.")
        else:
            text = (f"{one} gives at most {limit} MB per core. For the memory it asks for, "
                    f"Slurm gives this job {after} cores per node instead of {cpn}, after "
                    f"TRUBA's submit check, and the core-hours are charged for {after}.")
            if one in CPUS_PER_GPU and gpus:
                text += (f" On {one} that also breaks the {CPUS_PER_GPU[one]} cores per "
                         f"GPU: the extra cores leave the node's other GPUs without cores. "
                         f"{gpus} GPU(s) come with at most {cpn * limit // 1024} GB; for "
                         "more, ask for more GPUs and cores together.")
            warnings.append(text)

    if one in NODE_MEM_MB:
        mem = None
        if "mem" in opts:
            mem = memory_mb(opts["mem"])
        elif "mem-per-cpu" in opts and cpn is not None:
            per = memory_mb(opts["mem-per-cpu"])
            mem = per * cpn if per is not None else None
        if mem is not None and mem > NODE_MEM_MB[one]:
            problems.append(f"Asks for about {mem // 1024} GB per node, more than a {one} node "
                            f"has (about {NODE_MEM_MB[one] // 1024} GB). For more memory on one "
                            "node, the smp partition has 224 cores and nearly 4 TB.")

    if "chdir" in opts and not opts["chdir"].startswith("/arf/scratch/"):
        problems.append("Jobs run only from under /arf/scratch on TRUBA; --chdir points "
                        "elsewhere.")

    return {"directives": opts, "cpus_per_node": cpn, "gpus_per_node": gpus,
            "cpus_per_node_after_memory": after,
            "problems": problems, "warnings": warnings, "notes": notes}


# What a pending reason means, in TRUBA's terms where we know them.
PENDING_REASONS = {
    "Priority": "Waiting for its turn: higher-priority jobs are ahead. On TRUBA priority "
                "comes from the partition, the time waited (up to 14 days) and the job "
                "size; past usage and walltime do not change it.",
    "Resources": "Next in line, but the nodes it asked for are not free yet.",
    "AssocGrpCpuLimit": "Running jobs in the account already use all the cores the account "
                        "may use at once. It starts as they end. A single job larger than "
                        "that limit never starts: cancel it and ask for fewer cores.",
    "AssocGrpCPUMinutesLimit": "The account's core-hour quota is used up. More is granted "
                               "on request: acknowledge TRUBA in papers, add them on "
                               "portal.truba.gov.tr under Yayınlar with a public ORCID "
                               "profile, and write to trubadestek@tubitak.gov.tr.",
    "QOSMaxJobsPerUserLimit": "You already run as many jobs as your QOS or the partition "
                              "allows. It waits until some of them end.",
    "QOSMaxCpuPerUserLimit": "Your running jobs already use the most cores your QOS allows "
                             "per user. It waits until some of them end.",
    "Dependency": "Waiting for the job(s) named in --dependency.",
    "DependencyNeverSatisfied": "The job it depends on ended in a way that can never satisfy "
                                "the dependency. It will not start: cancel it.",
    "BeginTime": "Waiting for the start time set with --begin.",
    "JobHeldUser": "Held by you (sbatch --hold or scontrol hold). On TRUBA, scontrol "
                   "release is refused at the moment: TRUBA's submit check takes it for an "
                   "interactive job without a time limit (seen 2026-12-22). Cancel it with "
                   "scancel JOBID and submit it again without --hold, or ask "
                   "trubadestek@tubitak.gov.tr to release it.",
    "JobHeldAdmin": "Held by the administrators. Ask trubadestek@tubitak.gov.tr why.",
    "ReqNodeNotAvail": "A node the job can use is down, drained or reserved (often for "
                       "maintenance). The reason lists the nodes; it starts when they "
                       "return.",
    "PartitionTimeLimit": "The time limit is longer than the partition allows. It will not "
                          "start: lower it with scontrol update JobId=JOBID "
                          "TimeLimit=HH:MM:SS. On TRUBA scontrol then prints an error about "
                          "interactive jobs, but the change is made: squeue -j JOBID "
                          "-o %l shows the new limit.",
    "PartitionNodeLimit": "It asks for more nodes than the partition allows. It will not "
                          "start as it is.",
    "PartitionDown": "The partition is down. It starts when the partition returns.",
    "PartitionInactive": "The partition is inactive. It starts when the partition returns.",
    "Reservation": "Waiting for the reservation it asked for.",
    "None": "Just submitted: the scheduler has not looked at it yet.",
    "launch failed requeued held": "The job failed to start on its node and was held. Check "
                                   "sacct -j JOBID --format=JobID,State,NodeList. scontrol "
                                   "release is refused on TRUBA at the moment: cancel it "
                                   "(scancel JOBID) and submit it again, or ask "
                                   "trubadestek@tubitak.gov.tr to release it.",
}


def explain_reason(reason: str, job_id: str | None = None) -> str | None:
    """Plain words for a pending reason; with job_id, commands name that job."""
    text = PENDING_REASONS.get(reason)
    if text is None:
        base = reason.split("(", 1)[0].strip()   # "ReqNodeNotAvail, UnavailableNodes:..."
        base = base.split(",", 1)[0].strip()
        text = PENDING_REASONS.get(base)
    if text and job_id:
        text = text.replace("JOBID", job_id)
    return text
