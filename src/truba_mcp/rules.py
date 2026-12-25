"""TRUBA-specific knowledge: job-script checks and what pending reasons mean.

Every rule here comes from the myquota tips or slurm_runbook's
TRUBA_cluster_reference.md, both checked on the cluster. The checks are a
first pass only: ``sbatch --test-only`` on the cluster is the authority, and
the server always runs it as well.
"""

from __future__ import annotations

import re
from typing import Any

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
# kolyoz-cuda (ARF-ACC): 16 CPUs per GPU, H100 or H200 chosen with -C.
CPUS_PER_GPU = {"akya-cuda": 10, "barbun-cuda": 20, "kolyoz-cuda": 16}
GPUS_PER_NODE = {"akya-cuda": 4, "barbun-cuda": 2, "kolyoz-cuda": 4}
# debug's GPU nodes are akya-cuda and barbun-cuda nodes.
MAX_GPUS_PER_NODE = max(GPUS_PER_NODE["akya-cuda"], GPUS_PER_NODE["barbun-cuda"])
CPU_ONLY_PARTITIONS = {"hamsi", "orfoz", "barbun", "smp"}
OTHER_GPU_OPTIONS = ("gpus", "gpus-per-task", "gpus-per-socket")
# Cores and configured memory (MB) per node (sinfo; TRUBA_cluster_reference.md).
# kolyoz nodes count 64 CPUs: 32 cores with two threads each.
NODE_CORES = {"hamsi": 56, "orfoz": 112, "barbun": 40, "akya-cuda": 40,
              "barbun-cuda": 40, "smp": 224, "kolyoz-cuda": 64}
NODE_MEM_MB = {"hamsi": 191551, "orfoz": 256000, "barbun": 384000,
               "akya-cuda": 384000, "barbun-cuda": 384000, "smp": 4127980,
               "kolyoz-cuda": 1031257}
# The most memory a core gets (MaxMemPerCPU). A job asking for more per core is
# given more cores per task until it fits, after TRUBA's submit check, and is
# charged for them (seen with held jobs on 2026-12-22).
MAX_MEM_PER_CPU_MB = {"hamsi": 3401, "orfoz": 2170, "barbun": 9500, "smp": 17000,
                      "debug": 2170, "akya-cuda": 9500, "barbun-cuda": 9500,
                      "kolyoz-cuda": 16000}
# The memory a CPU gets when the job does not say (DefMemPerCPU), where it
# matters for the notes.
DEF_MEM_PER_CPU_MB = {"kolyoz-cuda": 14000}
# On kolyoz-cuda a --mem above that was kept as asked at submit (a held job with
# 16 CPUs and --mem=300G still had 16 CPUs); --mem-per-cpu above it doubled the
# CPUs as on ARF.
MEM_KEPT_AT_SUBMIT = {"kolyoz-cuda"}
MAX_WALLTIME_S = 3 * 86400
DEBUG_MAX_WALLTIME_S = 4 * 3600

# ARF-ACC: a separate Slurm cluster (named "cuda") used from cuda-ui
# (172.16.6.16), on the same /arf file system, for projects with access to it.
# palamut-cuda is in the documentation but was not open to the account used for
# checking (2026-12-22).
CLUSTERS = ("arf", "arf-acc")
ACC_PARTITIONS = {"kolyoz-cuda", "palamut-cuda"}
ARF_ACC_PARTITIONS = ACC_PARTITIONS
ACC_DEFAULT_PARTITION = "kolyoz-cuda"
# A job without --time gets the partition's DefaultTime: 2 minutes on every
# partition of ARF and ARF-ACC (scontrol show partition, 2026-12-25).
DEFAULT_TIME_S = {p: 120 for p in ("hamsi", "orfoz", "barbun", "smp", "debug", "akya-cuda",
                                   "barbun-cuda", "kolyoz-cuda")}
GPU_TYPES = {"kolyoz-cuda": ("H100", "H200")}
# kolyoz-cuda needs --nodes too, but a range such as 1-2 is accepted there.
NODES_GIVEN = {"kolyoz-cuda"}
# TRUBA's submit check refuses jobs on these partitions without an exact node
# count (-N 1; a range such as 1-2 is refused too), even when the cores per node
# are right. Checked with sbatch --test-only on 2026-12-21; debug and smp do
# not need it.
NODES_REQUIRED = {"hamsi", "orfoz", "barbun", "akya-cuda", "barbun-cuda"}
# The partition a job without --partition goes to (sinfo marks it with *).
DEFAULT_PARTITION = "orfoz"


def cluster_of(partition: str | None) -> str | None:
    """"arf-acc" for ARF-ACC partitions, "arf" for others, None when not named."""
    if not partition:
        return None
    return "arf-acc" if partition in ACC_PARTITIONS else "arf"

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
    if n is not None and "-" in opts.get("nodes", ""):
        return None            # a node range: how tasks split is Slurm's choice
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
        if not mem or partition in MEM_KEPT_AT_SUBMIT:   # --mem=0: the whole node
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


# Signs in a job script's commands that it uses GPUs, starts several GPU
# processes, or starts its tasks. Heuristics: they only lead to hints.
GPU_SIGNS = re.compile(
    r"--nv\b|cuda|nvhpc|nvidia|gpu|torch|tensorflow|keras|\bjax\b|cupy|rapids|vllm|"
    r"deepspeed|accelerate|lightning|transformers|pmemd|\bgmx|gromacs|alphafold|"
    r"colabfold|\bnemo\b|namd|lammps|\blmp\b|vasp|amber|\bopenmm|cryosparc|relion", re.I)
MULTI_GPU_SIGNS = re.compile(
    r"torchrun|torch\.distributed|accelerate\s+launch|deepspeed|horovodrun|\bmpirun\b|"
    r"\bmpiexec\b|\bsrun\b|nproc_per_node|-ntmpi|-gpu_id|CUDA_VISIBLE_DEVICES|"
    r"lightning|DataParallel|\+devices|-nb\s+gpu|--gpus?\b|num_gpus|n_gpus|devices=", re.I)
LAUNCHERS = re.compile(r"\bsrun\b|\bmpirun\b|\bmpiexec\b|\bparallel\b|greasy|"
                       r"xargs\s+-P|&\s*$|\bwait\b|torchrun|charmrun", re.I | re.M)
CONTAINER_RUN = re.compile(r"\b(apptainer|singularity)\s+(exec|run|shell)\b(?P<rest>.*)",
                           re.I)
# Program files a script runs (python x.py, bash x.sh, ./x): their text is
# searched for GPU_SIGNS_ERE when the script itself shows no GPU use.
PROGRAM_FILE = re.compile(
    r"(?:\bpython[\d.]*\s+(?:-\S+\s+)*|\b(?:ba)?sh\s+|(?<![\w/.])(?=\./))"
    r"(?P<f>[A-Za-z0-9_./~+\-]+\.(?:py|sh)|\./[A-Za-z0-9_.+\-]+)")
GPU_SIGNS_ERE = ("cuda|torch|tensorflow|keras|jax|cupy|numba|gpu|nvidia|accelerate|"
                 "lightning|vllm|deepspeed|transformers")
NO_GPU_SIGN = "Nothing in the script's commands points to GPU use"

# GPU use is not in TRUBA's accounting (ARF does not record it; ARF-ACC's
# gres/gpuutil stayed empty, 2026-12-22). This block, after a GPU job's
# #SBATCH lines, logs it every 30 s to gpu-usage-JOBID.csv in the job's
# folder and prints a summary to the job's output when the script ends.
# The logger is started inside $( ): it is not a child job of the script, so
# a bare `wait` in the script does not wait for it. It sees the first node's
# GPUs only.
GPU_LOG_FILE = "gpu-usage-{job_id}.csv"
GPU_LOG_BLOCK = r"""# truba-mcp: log GPU use every 30 s; print a summary when the script ends
TRUBA_MCP_GPU_LOG="$PWD/gpu-usage-$SLURM_JOB_ID.csv"
TRUBA_MCP_GPU_PID=$(nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -l 30 > "$TRUBA_MCP_GPU_LOG" 2>/dev/null & echo $!)
truba_mcp_gpu_summary() {
  kill "$TRUBA_MCP_GPU_PID" 2>/dev/null
  awk -F', *' '$3 ~ /^[0-9]+$/ { if (!($2 in n)) k++; n[$2]++; s[$2] += $3; if ($4 > m[$2]) m[$2] = $4; t[$2] = $5 }
    END { for (g in n) { a = s[g] / n[g]; printf "truba-mcp: GPU %s was busy %.0f%% on average (%d looks, every 30 s), memory up to %.1f of %.0f GiB%s\n", g, a, n[g], m[g] / 1024, t[g] / 1024, (m[g] < 100 ? " - nothing ran on it" : (a < 10 ? " - it sat mostly idle" : "")) }
          if (!k) print "truba-mcp: no GPU use was recorded" }' "$TRUBA_MCP_GPU_LOG" 2>/dev/null
}
trap truba_mcp_gpu_summary EXIT"""


# The GPU logging lines in a script (added by submit_job or copied by the user):
# left out when the script's own commands are judged, as they call nvidia-smi.
GPU_LOG_LINES = re.compile(r"(?ms)^TRUBA_MCP_GPU_LOG=.*?^trap truba_mcp_gpu_summary EXIT[^\n]*$")


def script_body(script: str) -> list[str]:
    """The script's command lines (after the #SBATCH block), without comments
    and without the GPU logging lines."""
    lines, in_header = [], True
    for raw in GPU_LOG_LINES.sub("", script).splitlines():
        line = raw.strip()
        if in_header and (not line or line.startswith("#")):
            continue
        in_header = False
        if line and not line.startswith("#"):
            lines.append(line)
    return lines


def program_files(script: str) -> list[str]:
    """Python and shell files the script's commands run, at most 10."""
    files: list[str] = []
    for line in script_body(script):
        for m in PROGRAM_FILE.finditer(line):
            f = m.group("f")
            if f not in files and ".." not in f:
                files.append(f)
    return files[:10]


def add_gpu_log(script: str) -> str:
    """The script with GPU_LOG_BLOCK after its #SBATCH block (sbatch reads
    directives only up to the first command), unless it logs GPU use already."""
    if "gpu-usage-" in script:
        return script
    lines = script.splitlines()
    at = 0
    for i, raw in enumerate(lines):
        line = raw.strip()
        if line and not line.startswith("#"):
            break
        at = i + 1
    return "\n".join(lines[:at] + GPU_LOG_BLOCK.splitlines() + lines[at:]) + "\n"


def usage_hints(script: str, opts: dict[str, str], gpus: int | None, cpn: int | None,
                program_text: str = "") -> tuple[list[str], list[str]]:
    """Signs that a job will not use what it reserves: (warnings, hints).
    The warning is sure (a container that cannot see the GPUs); hints are
    likely, judged from the script's commands (and program_text: words found
    in the programs it runs)."""
    body = script_body(script)
    text = "\n".join(body)
    warnings: list[str] = []
    hints: list[str] = []
    if not body:
        return warnings, hints
    if gpus:
        for line in body:
            m = CONTAINER_RUN.search(line)
            if m and not re.search(r"--nv\b|--nvccli\b", m.group("rest")):
                warnings.append(f"The job reserves {gpus} GPU(s) per node but runs a container "
                                f"without --nv ({line[:80]}): inside it the GPUs cannot be "
                                "seen, so they sit idle. Write apptainer exec --nv IMAGE ...")
                break
        if (not warnings and not GPU_SIGNS.search(text)
                and not GPU_SIGNS.search(program_text)):
            hints.append(f"{NO_GPU_SIGN} (a CUDA module, --nv for a container, a GPU build "
                         "of a program, a GPU library in the Python files it runs). If the "
                         f"program does not use the GPU, the {gpus} GPU(s) per node sit idle "
                         "while reserved. While it runs, job_usage shows how busy they are.")
        if gpus > 1 and not MULTI_GPU_SIGNS.search(text):
            hints.append(f"{gpus} GPUs per node, but nothing in the script spreads the work "
                         "over them (torchrun --nproc_per_node, one srun or MPI task per GPU, "
                         "or the program's own multi-GPU option). Many programs use only the "
                         "first GPU; the others sit idle. job_usage shows each GPU's use.")
    tasks = _int(opts.get("ntasks-per-node"))
    if tasks is None and _int(opts.get("ntasks")):
        tasks = _int(opts.get("ntasks")) // (_int((opts.get("nodes") or "1").split("-")[0]) or 1)
    if tasks and tasks > 1 and not LAUNCHERS.search(text):
        hints.append(f"{tasks} tasks per node are reserved, but no srun or mpirun starts them: "
                     "the commands run once, as one process. Unless the program starts its "
                     "own threads, most of the cores sit idle. A threaded program should ask "
                     "for -n 1 -c N (and use N threads); separate runs can share the job with "
                     "srun, GNU parallel or a job array.")
    return warnings, hints


def check_script(script: str, extra: dict[str, str] | None = None,
                 cluster: str = "arf", program_text: str = "") -> dict:
    """First-pass check of a job script against TRUBA's rules. cluster is where
    a script without --partition would go ("arf" or "arf-acc")."""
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
    if not parts and cluster == "arf-acc":
        notes.append(f"No --partition: on ARF-ACC the job goes to {ACC_DEFAULT_PARTITION}.")
        one: str | None = ACC_DEFAULT_PARTITION
    elif not parts:
        warnings.append(f"No --partition: the job goes to the default partition, "
                        f"{DEFAULT_PARTITION}. Name one (for example hamsi, orfoz, barbun, "
                        "debug) so the request is explicit.")
        one = DEFAULT_PARTITION
    else:
        one = parts[0] if len(parts) == 1 else None
        if len({cluster_of(p) for p in parts}) > 1:
            problems.append(f"{part} mixes partitions of ARF and ARF-ACC, two separate "
                            "clusters: a job goes to one of them.")
    cluster = cluster_of(one) or cluster

    if one in NODES_REQUIRED:
        nodes = opts.get("nodes", "")
        if not re.fullmatch(r"\d+", nodes):
            got = f"--nodes={nodes} is a range" if nodes else "no --nodes"
            problems.append(f"{one} needs an exact node count, such as --nodes=1 (-N 1): with "
                            f"{got}, TRUBA refuses the job even when the cores per node are "
                            "right.")

    if one in NODES_GIVEN and not opts.get("nodes"):
        problems.append(f"{one} needs --nodes (-N 1): without it TRUBA refuses the job with "
                        f"its cores-per-GPU message. A range such as -N 1-2 is accepted.")
    if one == "palamut-cuda":
        warnings.append("palamut-cuda was not open to the account these rules were checked "
                        "with; sbatch --test-only below shows whether it is open to yours.")

    cpn = cpus_per_node(opts)
    if one in CORES_PER_NODE and cpn is not None and cpn not in CORES_PER_NODE[one]:
        allowed = " or ".join(str(c) for c in sorted(CORES_PER_NODE[one]))
        problems.append(f"{one} accepts only {allowed} cores per node; this script asks for "
                        f"{cpn}. Single-core jobs and quick tests belong on the debug partition.")
    gpus = gpu_count(opts)
    other_gpu = [k for k in OTHER_GPU_OPTIONS if k in opts]
    item = gres_gpu(opts)
    if item and not re.fullmatch(r"gpu(:\d+)?", item):
        text = (f"TRUBA's GPUs have no type name, so --gres={item} matches no node. "
                f"Write --gres=gpu:{gpus or 1}.")
        if one in GPU_TYPES:
            text += f" On {one}, choose the GPU type with -C: " + " or ".join(
                f"-C {t}" for t in GPU_TYPES[one]) + "."
        problems.append(text)
    if one in GPU_TYPES and opts.get("constraint"):
        wanted = re.split(r"[|&,]", opts["constraint"])
        if not set(wanted) <= set(GPU_TYPES[one]):
            warnings.append(f"On {one}, -C chooses the GPU type: "
                            + " or ".join(GPU_TYPES[one]) + f"; -C {opts['constraint']} "
                            "matches no node.")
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
    if cpn is None and (one in CORES_PER_NODE or one in CPUS_PER_GPU):
        notes.append("Could not work out the cores per node from the script; "
                     "sbatch --test-only below has the final word.")

    t = opts.get("time")
    if t is None and one in DEFAULT_TIME_S:
        warnings.append(f"No --time: {one} gives such a job only "
                        f"{DEFAULT_TIME_S[one] // 60} minutes, then ends it. Set --time.")
    elif t is None:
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

    if one in MEM_KEPT_AT_SUBMIT and cpn and "mem" in opts:
        mem = memory_mb(opts["mem"]) or 0
        if mem > cpn * MAX_MEM_PER_CPU_MB[one]:
            notes.append(f"{one} gives at most {MAX_MEM_PER_CPU_MB[one]} MB per CPU; a --mem "
                         "above that was kept as asked at submit (checked with a held job), "
                         "but how Slurm treats it when the job starts was not checked. For "
                         "more memory, asking for more GPUs and CPUs together is safe.")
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
            text = (f"Asks for about {mem // 1024} GB per node, more than a {one} node has "
                    f"(about {NODE_MEM_MB[one] // 1024} GB).")
            if cluster == "arf":
                text += (" For more memory on one node, the smp partition has 224 cores and "
                         "nearly 4 TB.")
            problems.append(text)

    if cluster == "arf" and "chdir" in opts and not opts["chdir"].startswith("/arf/scratch/"):
        problems.append("Jobs run only from under /arf/scratch on TRUBA; --chdir points "
                        "elsewhere.")

    use_warnings, resource_use = usage_hints(script, opts, gpus, cpn, program_text)
    warnings += use_warnings

    return {"cluster": cluster, "directives": opts, "cpus_per_node": cpn,
            "gpus_per_node": gpus, "resource_use": resource_use,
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
                       "maintenance: a job whose time limit reaches into a maintenance "
                       "waits until it is over). The reason lists the nodes; it starts "
                       "when they return.",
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


# A short test run before a large job: one that needs several nodes, or a day
# or more, waits long to start, and a wrong path, module or input then shows
# only after that wait. debug (at most 4 hours) has nodes of each ARF type,
# chosen with -C; smp and ARF-ACC have no debug partition, so the test runs
# there with a short time limit. TRUBA accepted each suggested test run with
# sbatch --test-only on 2026-12-25 (a 2-node, 3-day orfoz job was estimated to
# start in 13 days, its 15-minute debug test in under 3 hours).
TEST_FIRST_NODES = 2
TEST_FIRST_SECONDS = 86400
TEST_TIME = "00:15:00"
DEBUG_FEATURES = {"hamsi": "hamsi", "orfoz": "orfoz", "barbun": "barbun",
                  "akya-cuda": "akya-cuda", "barbun-cuda": "barbun-cuda"}


def test_first(partition: str, nodes: int, seconds: int | None,
               cpus: int) -> dict[str, Any] | None:
    """The options and reason for a 15-minute test run before a large job, or
    None for a job that is small, short or already a test on debug."""
    if partition == "debug" or (nodes < TEST_FIRST_NODES
                                and (seconds or 0) < TEST_FIRST_SECONDS):
        return None
    from .failures import span
    size = (f"{cpus} cores on {nodes} node{'s' * (nodes != 1)}"
            + (f" for {span(seconds)}" if seconds else ""))
    feature = DEBUG_FEATURES.get(partition)
    if feature:
        options = {"partition": "debug", "constraint": feature, "time": TEST_TIME}
        where = f"on the debug partition, on {partition} nodes (-p debug -C {feature})"
    else:
        options = {"time": TEST_TIME}
        where = f"on {partition} with -t {TEST_TIME}"
    return {"options": options,
            "why": (f"This is a large job ({size}). Test the same script for 15 minutes "
                    f"first, {where}, with a small input or a few steps (and fewer nodes "
                    f"if it uses many). A short test usually starts much sooner, and a "
                    f"wrong path, module or input then shows before this job's wait: "
                    f"check_job_script with options {options} gives its start estimate.")}
