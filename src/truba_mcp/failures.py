"""Why a job failed: its Slurm state and exit code and the end of its output
and error files, sorted into a cause with TRUBA's own fix.

TRUBA's accounting keeps neither the job script nor the names of its output
files (AccountingStoreFlags is unset, and Slurm 23.02's sacct has no StdOut
field; checked 2026-12-25). It keeps the sbatch command line (SubmitLine) and
the job's folder (WorkDir), so the output files are found from the command
line and the script's #SBATCH lines as the script is now, or, failing that,
from files in the job's folder whose names carry the job ID. Slurm itself
knows the paths only for about 5 minutes after a job ends (MinJobAge).

Pure functions, tested offline; the server runs the commands.
"""

from __future__ import annotations

import re
import shlex
from typing import Any

from . import analysis, rules

# sacct -P fields, in this order (no -X: the steps carry MaxRSS and their own
# states). SubmitLine is last: the row is split at most len - 1 times.
FIELDS = ["job_id", "job_id_raw", "name", "state", "exit_code", "derived_exit_code",
          "partition", "alloc_cpus", "nodes", "alloc_tres", "max_rss", "elapsed_s",
          "timelimit_min", "node_list", "start", "end", "workdir", "submit_line"]
SACCT_FORMAT = ("JobID,JobIDRaw,JobName,State,ExitCode,DerivedExitCode,Partition,AllocCPUS,"
                "NNodes,AllocTRES,MaxRSS,ElapsedRaw,TimelimitRaw,NodeList,Start,End,WorkDir,"
                "SubmitLine")

NOT_STARTED = ("", "None", "Unknown")
UNFINISHED = {"PENDING", "RUNNING", "REQUEUED", "SUSPENDED", "RESIZING", "CONFIGURING",
              "COMPLETING", "STAGE_OUT", "REQUEUE_HOLD", "REQUEUE_FED", "SPECIAL_EXIT"}

# --- where the output went ----------------------------------------------------------

# sbatch options that take no value, so the word after them is not theirs.
FLAGS = {"exclusive", "hold", "parsable", "wait", "test-only", "requeue", "no-requeue",
         "overcommit", "oversubscribe", "spread-job", "use-min-nodes", "verbose", "quiet",
         "contiguous", "ignore-pbs", "no-kill", "help", "usage", "version", "get-user-env",
         "reboot", "spread-segments"}
SHORT_FLAGS = set("HhIkOQsVvW")


def submit_line(line: str) -> tuple[dict[str, str], str | None]:
    """The options on an sbatch command line, by long name, and the script it
    named (None for --wrap or a script given on standard input)."""
    try:
        words = shlex.split(line)
    except ValueError:
        words = line.split()
    i = next((k + 1 for k, w in enumerate(words) if w.rsplit("/", 1)[-1] == "sbatch"), 0)
    opts: dict[str, str] = {}
    while i < len(words):
        w = words[i]
        if w == "--":
            i += 1
            break
        if w.startswith("--"):
            name, eq, value = w[2:].partition("=")
            if not eq and name not in FLAGS and i + 1 < len(words):
                value = words[i + 1]
                i += 1
            opts[name] = value
        elif w.startswith("-") and len(w) > 1:
            if w[1] not in SHORT_FLAGS:
                value = w[2:]
                if not value and i + 1 < len(words):
                    value = words[i + 1]
                    i += 1
                opts[rules.SHORT_OPTIONS.get(w[:2], w[1])] = value
        else:
            break
        i += 1
    if "wrap" in opts or i >= len(words):
        return opts, None
    return opts, words[i]


def first_node(node_list: str) -> str:
    """The first node of a Slurm node list: orfoz[12-13,15] -> orfoz12."""
    m = re.match(r"([^\[,]+)(?:\[([^\]\-,]+))?", node_list.strip())
    if not m or node_list.strip() in ("", "None assigned"):
        return ""
    return m.group(1) + (m.group(2) or "")


def expand(pattern: str, job: dict[str, str], user: str) -> str:
    """An sbatch file name pattern (%j, %A_%a, %x, %u, %N, ...) for one job."""
    raw = job.get("job_id_raw", "")
    array, _, task = job.get("job_id", "").partition("_")
    values = {"j": raw, "J": raw, "A": array if task else raw, "a": task, "x": job.get("name", ""),
              "u": user, "N": first_node(job.get("node_list", "")), "n": "0", "t": "0",
              "s": "batch"}

    def sub(m: re.Match[str]) -> str:
        if m.group(2) == "%":
            return "%"
        v = values[m.group(2)]
        return v.zfill(int(m.group(1))) if m.group(1) and v.isdigit() else v
    return re.sub(r"%(\d{0,2})([%AajJsNnutx])", sub, pattern)


def output_files(job: dict[str, str], user: str, cmd_opts: dict[str, str],
                 script_opts: dict[str, str]) -> tuple[str, str]:
    """The job's standard output and error files, as full paths. Options on the
    command line win over the script's #SBATCH lines, as in sbatch; without
    --error, errors go to the output file."""
    array = "_" in job.get("job_id", "")
    out = cmd_opts.get("output") or script_opts.get("output") or (
        "slurm-%A_%a.out" if array else "slurm-%j.out")
    err = cmd_opts.get("error") or script_opts.get("error") or out
    wd = job.get("workdir", "").rstrip("/")

    def full(p: str) -> str:
        p = expand(p, job, user)
        return p if p.startswith("/") or not wd else f"{wd}/{p}"
    return full(out), full(err)


# --- what the logs say ---------------------------------------------------------------

# Signs in output and error files, strongest first: the first kind found is the
# cause when the state alone does not say.
SIGNS: list[tuple[str, re.Pattern[str]]] = [(k, re.compile(p)) for k, p in [
    ("gpu_out_of_memory", r"CUDA out of memory|torch\.(cuda\.)?OutOfMemoryError|"
                          r"CUBLAS_STATUS_ALLOC_FAILED|cudaErrorMemoryAllocation|"
                          r"RESOURCE_EXHAUSTED: Out of memory|out of memory on device"),
    ("out_of_memory", r"(?i)oom[-_ ]kill|Exceeded (job|step) memory limit|\bMemoryError\b|"
                      r"std::bad_alloc|Cannot allocate memory"),
    ("time_limit", r"DUE TO TIME LIMIT"),
    ("node_failure", r"DUE TO NODE FAILURE"),
    ("preempted", r"DUE TO PREEMPTION"),
    ("disk_quota", r"Disk quota exceeded|No space left on device"),
    ("gpu_not_visible", r"no CUDA-capable device is detected|Found no NVIDIA driver|"
                        r"No CUDA GPUs are available|Torch not compiled with CUDA enabled|"
                        r"CUDA driver version is insufficient|NVIDIA-SMI has failed|"
                        r"CUDA_ERROR_NO_DEVICE"),
    ("module_command_missing", r"\bmodule: command not found"),
    ("module_not_found", r"Unable to locate a modulefile|The following module\(s\) are unknown|"
                         r"Lmod has detected the following error"),
    ("shared_library", r"error while loading shared libraries|cannot open shared object file"),
    ("python_package", r"ModuleNotFoundError: No module named|ImportError: "),
    ("command_not_found", r"command not found"),
    ("illegal_instruction", r"Illegal instruction|SIGILL"),
    ("segfault", r"Segmentation fault|SIGSEGV|segfault"),
    ("mpi_error", r"MPI_ABORT|mpirun noticed|PMIX ERROR|Fatal error in PMPI|"
                  r"srun: error: .*(PMI|MPI)|UCX +ERROR"),
    ("permission_denied", r"Permission denied|PermissionError"),
    ("missing_file", r"No such file or directory|FileNotFoundError"),
    ("python_error", r"Traceback \(most recent call last\)"),
]]
MODULE_NAME = re.compile(r"Unable to locate a modulefile for '([^']+)'|are unknown: \"?([^\"\s]+)")
PYTHON_ERROR_LINE = re.compile(r"^[A-Za-z_][\w.]*(Error|Exception|Exit|Interrupt)\b.*")
EVIDENCE_LINES = 3
MAX_LINE = 300


def scan(logs: dict[str, str]) -> dict[str, list[dict[str, str]]]:
    """Lines that match each sign, per kind, in the order of SIGNS."""
    found: dict[str, list[dict[str, str]]] = {}
    for path, text in logs.items():
        for line in text.splitlines():
            for kind, rx in SIGNS:
                if rx.search(line):
                    hits = found.setdefault(kind, [])
                    if len(hits) < EVIDENCE_LINES:
                        hits.append({"file": path, "line": line.strip()[:MAX_LINE]})
                    break
    return {k: found[k] for k, _ in SIGNS if k in found}


def missing_module(logs: dict[str, str]) -> str:
    """The module that module load could not find, if the logs name it."""
    for text in logs.values():
        m = MODULE_NAME.search(text)
        if m:
            return m.group(1) or m.group(2)
    return ""


def python_error(logs: dict[str, str]) -> str:
    """The last exception line of a Python traceback, if any."""
    last = ""
    for text in logs.values():
        if "Traceback (most recent call last)" not in text:
            continue
        for line in text.splitlines():
            if PYTHON_ERROR_LINE.match(line.strip()):
                last = line.strip()[:MAX_LINE]
    return last


# --- the cause ----------------------------------------------------------------------

def _exit(code: str) -> tuple[int, int]:
    a, _, b = code.partition(":")
    return (int(a) if a.isdigit() else 0, int(b) if b.isdigit() else 0)


def _gb(mb: float | None) -> float | None:
    return round(mb / 1024, 1) if mb else None


def _span(seconds: int) -> str:
    """3 days, 4 hours, 1 hour 05 min, 10 min, 45 s."""
    seconds = max(seconds, 0)
    d, rest = divmod(seconds, 86400)
    h, rest = divmod(rest, 3600)
    m, s = divmod(rest, 60)
    if d and not seconds % 86400:
        return f"{d} day{'s' * (d != 1)}"
    if d:
        h += 24 * d
    if h and not m and not s:
        return f"{h} hour{'s' * (h != 1)}"
    if h:
        return f"{h} h {m:02d} min"
    return f"{m} min" if m else f"{s} s"


def _mem_fix(partition: str, cores_per_node: int | None) -> str:
    per_core = rules.MAX_MEM_PER_CPU_MB.get(partition)
    if not per_core:
        return ("Memory comes with cores on TRUBA: ask for more cores, or for more memory "
                "per core (--mem-per-cpu), and check the request with check_job_script.")
    text = (f"Memory comes with cores on TRUBA: on {partition} each core brings at most "
            f"{per_core:,} MB")
    if cores_per_node:
        text += (f", so {cores_per_node} core{'s' * (cores_per_node != 1)} per node "
                 f"give{'s' * (cores_per_node == 1)} {per_core * cores_per_node / 1024:.1f} GB")
    text += (". Ask for more cores per node, or for more memory per core up to that "
             "(--mem-per-cpu); a request above it makes Slurm add cores, and they are "
             "charged. check_job_script shows how many cores a memory request gives.")
    if partition not in ("barbun", "smp") and partition in rules.CPU_ONLY_PARTITIONS:
        text += (f" For more memory per core: barbun ({rules.MAX_MEM_PER_CPU_MB['barbun']:,} "
                 f"MB) or smp ({rules.MAX_MEM_PER_CPU_MB['smp']:,} MB).")
    return text


def diagnose(rows: list[dict[str, str]], logs: dict[str, str], my_uid: str) -> dict[str, Any]:
    """The cause of one job's end, from its sacct rows (the job and its steps)
    and the ends of its output and error files (path -> text)."""
    job = next(r for r in rows if "." not in r["job_id"])
    steps = [r for r in rows if "." in r["job_id"] and not r["job_id"].endswith(".extern")]
    state = job["state"]
    base = state.split()[0] if state else ""
    code, signal = _exit(job["exit_code"])
    partition = job["partition"]
    nodes = int(job["nodes"]) if job["nodes"].isdigit() else 0
    cores = int(job["alloc_cpus"]) if job["alloc_cpus"].isdigit() else 0
    cpn = cores // nodes if nodes and cores else None
    mem_mb = analysis.size_mb(analysis.tres(job["alloc_tres"], "mem") or "")
    peaks = [analysis.size_mb(s["max_rss"]) for s in steps if s.get("max_rss")]
    peak_mb = max((p for p in peaks if p), default=None)
    elapsed = int(job["elapsed_s"]) if job["elapsed_s"].isdigit() else 0
    limit_min = int(job["timelimit_min"]) if job["timelimit_min"].isdigit() else 0
    started = job["start"] not in NOT_STARTED
    signs = scan(logs)
    step_states = {s["state"].split()[0] for s in steps if s["state"]}

    facts: dict[str, Any] = {
        "job_id": job["job_id"], "name": job["name"], "state": state,
        "exit_code": job["exit_code"], "partition": partition, "nodes": nodes,
        "cores": cores, "node_list": job["node_list"], "start": job["start"],
        "end": job["end"], "elapsed": _span(elapsed) if started else "never started",
        "time_limit": _span(limit_min * 60) if limit_min else "",
        "memory_reserved_per_node_gb": _gb(mem_mb / nodes) if mem_mb and nodes else None,
        "peak_memory_one_task_gb": _gb(peak_mb), "workdir": job["workdir"],
    }
    failed_steps = [{"step": s["job_id"].split(".", 1)[1], "name": s["name"],
                     "state": s["state"], "exit_code": s["exit_code"]}
                    for s in steps if s["state"] and not s["state"].startswith("COMPLETED")]

    def result(cause: str, explanation: str, fix: list[str]) -> dict[str, Any]:
        out: dict[str, Any] = {"cause": cause, "explanation": explanation, "fix": fix,
                               "job": facts}
        if failed_steps:
            out["steps_that_did_not_complete"] = failed_steps
        if cause in signs:
            out["evidence"] = signs[cause]
        others = [{"kind": k, **v[0]} for k, v in signs.items() if k != cause]
        if others:
            out["other_signs"] = others[:4]
        return out

    if base in UNFINISHED:
        return result("not_finished", f"The job has not finished: it is {state}.",
                      ["why_pending explains a waiting job; job_usage shows how a running "
                       "job uses its cores and GPUs."])

    lead = ("Slurm says the job completed (exit code 0), but its output shows an error: "
            if base == "COMPLETED" and code == 0 else "")
    if base == "OUT_OF_MEMORY" or "OUT_OF_MEMORY" in step_states or "out_of_memory" in signs:
        text = ("The job ran out of memory: Slurm stopped it when it used more than it "
                "reserved" if base == "OUT_OF_MEMORY" or "OUT_OF_MEMORY" in step_states
                else lead + "The program ran out of memory")
        if facts["memory_reserved_per_node_gb"]:
            text += f" ({facts['memory_reserved_per_node_gb']} GB per node)"
        if facts["peak_memory_one_task_gb"]:
            text += f"; the largest task reached {facts['peak_memory_one_task_gb']} GB"
        return result("out_of_memory", text + ".", [_mem_fix(partition, cpn)])

    if base == "TIMEOUT" or "time_limit" in signs:
        longest = rules.DEBUG_MAX_WALLTIME_S if partition == "debug" else rules.MAX_WALLTIME_S
        fix = []
        if limit_min * 60 < longest:
            fix.append(f"Give it more time with --time, up to {_span(longest)} on {partition}.")
        fix.append("Work longer than that needs checkpoints: save progress regularly and "
                   "continue in a new job. More cores help only if the program uses them "
                   "(job_efficiency shows how busy they were).")
        return result("time_limit", f"The job reached its time limit ({facts['time_limit']}) "
                      "and Slurm stopped it.", fix)

    if base in ("NODE_FAIL", "BOOT_FAIL") or "node_failure" in signs:
        return result("node_failure", f"A node of the job failed ({job['node_list']}): the "
                      "job did not cause it.",
                      ["Submit it again. If it happens again on the same node, write to "
                       "trubadestek@tubitak.gov.tr with the job ID and the node."])

    if base == "PREEMPTED" or "preempted" in signs:
        return result("preempted", "Slurm stopped the job to make room for another "
                      "(preemption).", ["Submit it again; with checkpoints it can continue "
                                        "where it stopped."])

    if base == "DEADLINE":
        return result("deadline", "The job could not finish before its --deadline.",
                      ["Give a later --deadline, or none."])

    if base == "CANCELLED":
        by = state.split("by", 1)[1].strip() if " by " in state else ""
        when = (f"after running {facts['elapsed']}" if started else "before it started")
        if by and by == my_uid:
            return result("cancelled_by_you", f"You cancelled it (scancel), {when}.", [])
        if by == "0":
            return result("cancelled_by_admin", f"It was cancelled by root, {when}: by the "
                          "administrators or by the system (for example before maintenance).",
                          ["If no message explains it, ask trubadestek@tubitak.gov.tr, with "
                           "the job ID."])
        return result("cancelled_by_other", f"It was cancelled {when}"
                      + (f" by another account (user ID {by}), most likely an administrator."
                         if by else "."),
                      ["If no message explains it, ask trubadestek@tubitak.gov.tr, with "
                       "the job ID."])

    kinds = [k for k in signs if k not in ("time_limit", "node_failure", "preempted",
                                          "out_of_memory")]
    cause = kinds[0] if kinds else ""
    if not cause:
        if code == 127:
            cause = "command_not_found"
        elif code == 126:
            cause = "permission_denied"
        elif signal == 11 or code == 139:
            cause = "segfault"
        elif signal == 4 or code == 132:
            cause = "illegal_instruction"
        elif signal == 9 or code == 137:
            cause = "killed"
    if base == "COMPLETED" and code == 0 and signal == 0 and not cause:
        return result("completed", "The job completed with exit code 0, and nothing in "
                      "the end of its output looks like an error.", [])
    wd = job["workdir"] or "the job's folder"
    texts: dict[str, tuple[str, list[str]]] = {
        "gpu_out_of_memory": (
            "The program ran out of GPU memory (the memory on the GPU, not the node's).",
            ["Use a smaller batch or model, or mixed precision; spread it over more GPUs "
             "if the program supports that."
             + (" On kolyoz-cuda the H200 (-C H200) has more memory than the H100."
                if partition == "kolyoz-cuda" else "")]),
        "disk_quota": (
            "The disk quota (or the disk) was full, so the program could not write.",
            ["quota shows your disk use. Delete or move files you no longer need; write "
             "large output under /arf/scratch/USERNAME."]),
        "gpu_not_visible": (
            "The program found no GPU.",
            [f"{partition} has no GPUs: use akya-cuda, barbun-cuda or (on ARF-ACC) "
             "kolyoz-cuda, with --gres=gpu:N." if partition in rules.CPU_ONLY_PARTITIONS else
             "Ask for the GPUs with --gres=gpu:N (TRUBA counts only --gres=gpu:N or "
             "--gpus-per-node). In a container, add --nv (apptainer exec --nv ...). A "
             "PyTorch or TensorFlow built without CUDA sees no GPU: load the CUDA module "
             "and use a CUDA build."]),
        "module_command_missing": (
            "The job had no module command, so module load did nothing. This happens "
            "when a job is submitted from a shell where modules are not set up, for "
            "example with ssh HOST sbatch job.sh or with --export=NONE.",
            ["Start the script with #!/bin/bash -l (a login shell sets up modules on the "
             "compute node; checked on TRUBA), or submit from a normal terminal on the "
             "login node."]),
        "module_not_found": (
            "A module load failed: there is no module "
            + (f"named {missing_module(logs)}" if missing_module(logs) else "by that name")
            + ". Names are case-sensitive, and ARF and ARF-ACC have different modules.",
            ["find_module shows the exact names on each cluster; load them with their "
             "version."]),
        "shared_library": (
            "The program could not find a library it needs (a .so file).",
            ["Load in the job script the modules the program was built with (find_module "
             "finds them), so the job does not depend on what was loaded when it was "
             "submitted."]),
        "python_package": (
            "Python could not import a package: the job ran a Python where it is not "
            "installed.",
            ["Activate the same environment in the job script (for example source "
             "ENV/bin/activate, or conda activate NAME after loading the module that "
             "provides conda), or call that environment's python by its full path."]),
        "command_not_found": (
            "A command was not found (exit code 127).",
            ["Load the module that provides it in the job script, or give its full path; "
             "check the spelling."]),
        "illegal_instruction": (
            "The program used a processor instruction this node does not have: it was "
            "probably built for a newer processor (for example with -march=native on "
            "another node).",
            ["Build it without -march=native, or for the oldest partition it will run on, "
             "or build it in a job on the same partition."]),
        "segfault": (
            "The program crashed (segmentation fault).",
            ["Often a bug, or libraries that differ from the ones it was built with: load "
             "the same modules as when it was built. Run it on debug with a small input "
             "to find where it crashes."]),
        "killed": (
            "The program was killed (signal 9).",
            ["This is often memory: job_efficiency shows its peak memory. "
             + _mem_fix(partition, cpn)]),
        "mpi_error": (
            "The MPI run failed or one of its processes stopped.",
            ["Start it with srun, or with the mpirun of the same MPI module it was built "
             "with, and match the number of tasks to the processes it expects. The first "
             "error above the MPI message is usually the real cause."]),
        "permission_denied": (
            "Permission was denied (a file or folder could not be opened, or a program "
            "is not executable).",
            ["Make the program executable (chmod +x), and write only to your own folders: "
             "jobs run under /arf/scratch/USERNAME."]),
        "missing_file": (
            "A file or folder the job needed was not there.",
            [f"Relative paths start from the job's folder ({wd}). Check the path; a file "
             "an earlier step should have written may be missing because that step "
             "failed."]),
        "python_error": (
            "Python stopped with an error"
            + (f": {python_error(logs)}" if python_error(logs) else "") + ".",
            ["The error is in the program, not in Slurm: the traceback in the log shows "
             "where."]),
    }
    if cause in texts:
        text, fix = texts[cause]
        return result(cause, lead + text, fix)
    return result("program_error", f"The program ended with exit code {code}"
                  + (f" (signal {signal})" if signal else "")
                  + "; the end of its output shows no known error.",
                  ["Read log_tail. job_efficiency shows how it used its cores and memory."])
