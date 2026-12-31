"""TRUBA notes for AI agents (an AGENTS.md), built from the rules module.

The numbers in the tables come from rules.py, which the live tests check
against TRUBA; the prose was checked from a regular user account or against
docs.truba.gov.tr on rules.CHECKED. Users can save it as AGENTS.md in their own
project folder (`truba-mcp agents-md > AGENTS.md`); the MCP server also offers
it as the resource truba://agents.md and through the truba_guide tool.
"""

from __future__ import annotations

import re

from . import rules

SECTIONS = ["how-to-work", "where", "partitions", "job-scripts", "gpu", "memory",
            "interactive", "arf-acc", "after-submitting", "using-what-you-reserve", "files",
            "policies", "mcp-tools"]


def _partition_table() -> str:
    rows = ["| Partition | Cores per node TRUBA accepts | GPUs per node | Memory per core, at most "
            "| Memory per node | Longest job |",
            "| --- | --- | --- | --- | --- | --- |"]
    days = rules.MAX_WALLTIME_S // 86400
    for p in ("hamsi", "orfoz", "barbun", "akya-cuda", "barbun-cuda", "smp", "debug"):
        if p in rules.CPUS_PER_GPU:
            per = rules.CPUS_PER_GPU[p]
            cores = " or ".join(str(per * g) for g in range(1, rules.GPUS_PER_NODE[p] + 1))
            cores += f" ({per} per GPU)"
        elif p in rules.CORES_PER_NODE:
            cores = " or ".join(str(c) for c in sorted(rules.CORES_PER_NODE[p]))
        else:
            cores = "any" + (f", up to {rules.NODE_CORES[p]}" if p in rules.NODE_CORES else "")
        gpus = {"akya-cuda": "4 (V100 16 GB)", "barbun-cuda": "2 (P100 16 GB)",
                "debug": "up to 4, on its GPU nodes"}.get(p, "none")
        mem = f"{rules.MAX_MEM_PER_CPU_MB[p]:,} MB"
        mb = rules.NODE_MEM_MB.get(p)
        node = ("depends on the node" if mb is None else
                f"about {round(mb / 1024 / 1024)} TB" if mb >= 1024 * 1024 else
                f"about {mb // 1024} GB")
        longest = (f"{rules.DEBUG_MAX_WALLTIME_S // 3600} hours" if p == "debug"
                   else f"{days} days")
        rows.append(f"| {p} | {cores} | {gpus} | {mem} | {node} | {longest} |")
    return "\n".join(rows)


def _gpu_memory() -> str:
    out = []
    for p, per in rules.CPUS_PER_GPU.items():
        if rules.cluster_of(p) != "arf":
            continue
        gb = per * rules.MAX_MEM_PER_CPU_MB[p] // 1024
        out.append(f"{p}: about {gb} GB per GPU ({per} cores x "
                   f"{rules.MAX_MEM_PER_CPU_MB[p]:,} MB)")
    return "; ".join(out)


# What each tool answers, for the table in the notes; tests compare it with
# the server's tools.
TOOLS = [
    ("Is the cluster reachable, as whom?", ["check_connection"]),
    ("What does TRUBA announce at login?", ["announcements"]),
    ("Core-hours, cores at once, QOS, disk quota", ["quota"]),
    ("What is in the queue, why does a job wait?", ["my_jobs", "why_pending", "job_details"]),
    ("Will this script be accepted, and when would it start?", ["check_job_script"]),
    ("What happened to finished jobs?", ["job_history", "job_efficiency", "read_file"]),
    ("Why did a job fail, and how to fix it?", ["why_failed"]),
    ("Is this job using the cores and GPUs it reserved (now, or when it ended)?",
     ["job_usage"]),
    ("Are my jobs sized well?", ["efficiency_summary"]),
    ("How long do my jobs really wait?", ["wait_times"]),
    ("What do the partitions allow, what is free?", ["partitions"]),
    ("Is a program installed?", ["find_module"]),
    ("Folders and job output", ["list_files", "read_file"]),
    ("Documentation (docs.truba.gov.tr and more)", ["search_docs"]),
    ("These notes, or one section", ["truba_guide"]),
]
OPT_IN_TOOLS = ["submit_job", "cancel_job", "submit_limits"]
TOOL_NAMES = sorted({t for _, ts in TOOLS for t in ts} | set(OPT_IN_TOOLS))


def _tool_table() -> str:
    rows = ["| Question | Tool |", "| --- | --- |"]
    rows += [f"| {q} | {', '.join(ts)} |" for q, ts in TOOLS]
    rows.append("| Submit or cancel (only when the user turned them on; each call "
                f"needs the user's approval) | {', '.join(OPT_IN_TOOLS)} |")
    return "\n".join(rows)


def _acc_table() -> str:
    p = "kolyoz-cuda"
    per, gpus = rules.CPUS_PER_GPU[p], rules.GPUS_PER_NODE[p]
    limit, default = rules.MAX_MEM_PER_CPU_MB[p], rules.DEF_MEM_PER_CPU_MB[p]
    days = rules.MAX_WALLTIME_S // 86400
    rows = [
        ("CPUs per GPU", f"exactly {per} per node: " + ", ".join(
            f"{g} GPU{'s' if g > 1 else ''} {per * g}" for g in range(1, gpus + 1))),
        ("Asking for GPUs", "--gres=gpu:N or --gpus-per-node=N; not --gpus, not "
                            "--gres=gpu:h100:1"),
        ("GPU type", " or ".join(f"-C {t}" for t in rules.GPU_TYPES[p])
         + " (without -C: either)"),
        ("Nodes", "--nodes is required; a range such as -N 1-2 is accepted"),
        ("Memory per CPU", f"{default:,} MB unless asked, at most {limit:,} MB: about "
                           f"{per * limit // 1024} GB per GPU"),
        ("Time", f"at most {days} days; a job without --time gets only "
                 f"{rules.DEFAULT_TIME_S[p] // 60} minutes"),
        ("No --partition", f"the job goes to {rules.ACC_DEFAULT_PARTITION}"),
        ("Interactive", "srun on kolyoz-cuda, with -t of at most 24 hours"),
    ]
    return "\n".join(["| | kolyoz-cuda |", "| --- | --- |"]
                     + [f"| {k} | {v} |" for k, v in rows])


def build() -> str:
    """The whole AGENTS.md text."""
    checked = rules.CHECKED
    required = ", ".join(sorted(rules.NODES_REQUIRED))
    return f"""\
# TRUBA (ARF and ARF-ACC): notes for AI agents

Unofficial notes for agents that help TRUBA users, written from a regular user
account, not by TRUBA staff. The rules marked "checked" were tested on the
cluster on {checked} with `sbatch --test-only`, held jobs or small test jobs;
the rest comes from the official documentation at https://docs.truba.gov.tr
(mostly Turkish). When TRUBA's own answer (`sbatch --test-only`, `sinfo`, the
truba MCP tools) differs from this file, TRUBA is right: say so to the user.
Generated by truba-mcp; save it as AGENTS.md in a project folder to use it.

<!-- section: how-to-work -->
## How to work

- Use the live answer for the user's own situation (quota, queue, limits, why a
  job waits). If the truba MCP server is connected, use its tools; otherwise
  the commands named here.
- Check every job script before it is submitted (`sbatch --test-only`, or the
  check_job_script tool) and show the user the result. `sbatch --test-only`
  does not check how many cores the account may use at the same time (quota):
  a larger job is accepted but never starts. check_job_script checks it.
- TRUBA shows announcements and warnings about the user's own account at
  login, in a pop-up box that many SSH apps and editors never show (checked).
  Read them (the announcements tool) and tell the user what they say.
- Ask the user before anything that submits, cancels, overwrites or deletes.
- Never use sudo or root, and never another person's account. Users cannot
  install system packages.

<!-- section: where -->
## Where things run

- Login nodes arf-ui1 to arf-ui5 (172.16.6.11 to 172.16.6.15) are reachable
  only over the TRUBA VPN. Use them to edit files and to submit and watch jobs.
  Compiling and computing belong on compute nodes, in a batch job or an
  interactive job on debug: load on the login nodes can get the account
  suspended.
- Jobs run from under /arf/scratch/$USER: TRUBA refuses a job whose working
  directory is elsewhere (checked). Submit from there, or set --chdir there.
- kolyoz-cuda (H100 and H200 GPUs) is on ARF-ACC, a separate cluster with its
  own login node and access: see "ARF-ACC" below. It does not appear from
  arf-ui1 to arf-ui5.

<!-- section: partitions -->
## ARF partitions a regular user can use (checked)

{_partition_table()}

- debug mixes node types; choose one with -C orfoz, -C hamsi, -C barbun,
  -C akya-cuda or -C barbun-cuda. It is for tests and interactive work.
- smp is one large node (orkinos1) for jobs that need a lot of memory.
- `sinfo -s` or the partitions tool shows what is free now.

<!-- section: job-scripts -->
## Job scripts: TRUBA's submit rules (checked)

1. Give an exact node count, such as `-N 1`, on {required}, and when no
   partition is named (the default is {rules.DEFAULT_PARTITION}). A range such
   as `-N 1-2`, or no -N, is refused.
2. The cores per node must be one of the counts in the table. TRUBA counts
   them from --ntasks-per-node, -n/--ntasks and -c/--cpus-per-task. With none
   of these the job has 1 core, even with --exclusive, and is refused there.
   Older documentation gives 110 for orfoz and 54 or 28 for hamsi: TRUBA
   refuses those now.
3. Always set `-t`: a job without it gets only 2 minutes, on every partition
   (checked). The longest time is 3 days (debug: 4 hours) and is not
   extended: write checkpoints and chain jobs with
   `--dependency=afterany:JOBID`. Shorter limits often start much sooner.
4. The first line must be an interpreter line such as `#!/bin/bash`.
5. Regular users run with QOS normal. Name the account with `-A` (often the
   user name; the quota tool or `myquota` shows it).
6. `-C weka` is accepted but no longer needed (/arf is Lustre now).

Slurm's start estimate (`sbatch --test-only`) is pessimistic for small, short
jobs: on {checked}, one-minute test jobs started within a minute on five of
seven partitions against estimates of days to weeks.

Test a large job (several nodes, or a day or more) for 15 minutes first, with
a small input: on debug with its node type (`-p debug -C orfoz -t 00:15:00`;
also hamsi, barbun, akya-cuda, barbun-cuda), and on smp or kolyoz-cuda, which
have no debug partition, with `-t 00:15:00`. TRUBA accepts these (checked).

```bash
#!/bin/bash
#SBATCH -p hamsi
#SBATCH -A USERNAME
#SBATCH -N 1
#SBATCH --ntasks-per-node=56
#SBATCH -t 1-00:00:00
#SBATCH -o slurm-%j.out
module load ...
srun ./program
```

<!-- section: gpu -->
## GPU jobs (checked)

- Ask for GPUs only with `--gres=gpu:N` or `--gpus-per-node=N` (N per node).
  TRUBA refuses `--gpus=N` and `--gpus-per-task=N` as jobs with no GPU
  request, and `--gres=gpu:v100:1`: its GPUs have no type name.
- Cores per GPU, exactly: akya-cuda 10, barbun-cuda 20, per node. 1 GPU takes
  10 or 20 cores, 2 GPUs 20 or 40, and so on. `--cpus-per-gpu` is not counted:
  give the cores with --ntasks-per-node or -c.
- The GPU partitions run only jobs that ask for a GPU, and hamsi, orfoz,
  barbun and smp have none. For short GPU tests use debug with -C akya-cuda or
  -C barbun-cuda: any core count, up to 4 GPUs per node, 4 hours.
- akya-cuda nodes have 1.4 TB of NVMe under /tmp for heavy I/O (docs).

```bash
#!/bin/bash
#SBATCH -p akya-cuda
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 10
#SBATCH --gres=gpu:1
#SBATCH -t 1-00:00:00
```

<!-- section: memory -->
## Memory (checked)

- Each core comes with at most the memory per core in the table. A job may
  ask for more (--mem, --mem-per-cpu) and is accepted, but Slurm then gives it
  more cores, after TRUBA's check, and charges core-hours for them. Example:
  10 cores, 1 GPU and --mem=200G on akya-cuda becomes 30 cores, and the node's
  other GPUs are left without cores. When more memory is needed, ask for more
  cores (and GPUs) with it; for a lot of memory on one node, use smp.
- GPU memory budget: {_gpu_memory()}.
- `--mem=0` means all of the node's memory.

<!-- section: interactive -->
## Interactive work (checked)

On ARF, interactive jobs run only on debug, and need a time limit (without
`-t`, srun is refused):

```bash
srun -p debug -C hamsi -N 1 -n 1 -c 4 -t 00:30:00 --pty bash -i
srun -p debug -C akya-cuda -N 1 -n 1 -c 10 --gres=gpu:1 -t 00:30:00 --pty bash -i
```

Open OnDemand (https://openondemand.yonetim, VPN) also offers desktops,
Jupyter, RStudio and MATLAB sessions (docs).

The cores of an interactive session stay reserved while it is open, used or
not, and count in efficiency reports: ask for the few cores the session needs
and end it when done.

<!-- section: arf-acc -->
## ARF-ACC: kolyoz-cuda (checked)

- A separate Slurm cluster with its own login node, cuda-ui (172.16.6.16,
  over the TRUBA VPN), and its own queue, job IDs, core-hour and core limits
  (`myquota` on cuda-ui shows them) and modules (among them nvhpc). Home and
  /arf/scratch are the same as on ARF.
- It is open only to some projects (docs: research centres' infrastructure
  projects and projects under contract with ULAKBİM); others use akya-cuda
  or barbun-cuda on ARF. Submit from cuda-ui.
- A kolyoz-cuda node has {rules.NODE_CORES["kolyoz-cuda"]} CPUs (32 cores with two threads each),
  {rules.GPUS_PER_NODE["kolyoz-cuda"]} GPUs (H100 80 GB or H200 141 GB), about 1 TB of memory,
  and 7 TB of NVMe under /tmp (docs).

{_acc_table()}

`--mem-per-cpu` above the most a CPU gets doubles the CPUs after TRUBA's check,
as on ARF; a `--mem` above it was kept as asked at submit. palamut-cuda, named
in the docs, was not open to the account used for checking.

```bash
#!/bin/bash
#SBATCH -p kolyoz-cuda
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --gres=gpu:1
#SBATCH -C H100
#SBATCH -t 1-00:00:00
```

<!-- section: after-submitting -->
## After submitting

- `squeue -u $USER` (queue), `scontrol show job JOBID` (details),
  `sacct -j JOBID` (finished jobs), `seff JOBID` (efficiency).
- Common reasons for waiting: Priority (higher-priority jobs first; priority
  grows with waiting time), Resources (next in line), AssocGrpCpuLimit (the
  account uses all the cores it may at once), AssocGrpCPUMinutesLimit (the
  core-hour quota is used up), ReqNodeNotAvail (nodes down or reserved, often
  for maintenance), JobHeldUser (held).
- Planned maintenance is a reservation. `scontrol show reservation` lists it
  on ARF-ACC; ARF shows users only the reservations they may use, so a
  maintenance there does not show (PrivateData, checked). A job starts on nodes a maintenance holds only if its time
  limit ends before the maintenance begins; otherwise it waits until the
  maintenance is over. A shorter time limit, set before submitting or with
  `scontrol update` below, can let it run first.
- A held job cannot be released by users at the moment: TRUBA refuses
  `scontrol release` (checked). Cancel it with `scancel JOBID` and submit it
  again without --hold.
- A waiting job's priority grows with its waiting time, for up to 14 days
  (PriorityWeightAge, checked); fair share does not count. Cancelling it and
  submitting again starts from zero, so change a waiting job instead of
  cancelling it where possible.
- To lower a waiting job's time limit, `scontrol update JobId=JOBID
  TimeLimit=HH:MM:SS` works, although it prints an error about interactive
  jobs; `squeue -j JOBID -o %l` shows the new limit (checked).
- TRUBA watches efficiency. If `seff` shows CPU efficiency far below 100%,
  ask for fewer cores, or run many serial tasks as a job array or with GREASY.
- When a job failed, read its state and exit code (`sacct -j JOBID`) and the
  end of its output and error files. OUT_OF_MEMORY means more memory than its
  cores bring: ask for more cores. TIMEOUT means the time limit. TRUBA does
  not keep job scripts, and Slurm forgets the output file names a few minutes
  after the end (checked).
- A job submitted from a shell without modules (for example `ssh HOST sbatch
  job.sh`, or with --export=NONE) has no `module` command: "module: command
  not found". Start the script with `#!/bin/bash -l` (checked). TRUBA's
  modules are Environment Modules: a wrong name gives "Unable to locate a
  modulefile".
- Support: trubadestek@tubitak.gov.tr, by e-mail, with the user name, project,
  job ID, software and version, loaded modules, the full path of the working
  folder, the job script's name, the node list, the error messages and the
  steps that lead to the error (docs).

<!-- section: using-what-you-reserve -->
## Using what the job reserves

Reserved cores and GPUs are charged, and kept from others, whether the
program uses them or not; TRUBA watches this. Many users do not know when
their job leaves a GPU idle. Check before and after:

- Before submitting, check_job_script lists `resource_use` hints, and a
  warning for a container run without `--nv` (it cannot see the GPUs). The
  hints flag:
  - a GPU job whose commands show no GPU use (no CUDA module, no `--nv`, no GPU
    library in the Python files it runs);
  - several GPUs and nothing that spreads the work over them;
  - many tasks and no srun or mpirun to start them.

  Show them to the user before submitting.
- Common causes:
  - a CPU-only build of the program, or of PyTorch or TensorFlow;
  - a container run without `--nv`;
  - a program that uses only the first of several GPUs (use `torchrun
    --nproc_per_node=N`, one srun task per GPU, or the program's multi-GPU
    option);
  - a threaded program given tasks (`-n N`) instead of threads (`-n 1 -c N`);
  - data loading too slow to keep the GPU busy.
- While the job runs, job_usage shows how busy its cores are. For a GPU job it
  also shows each GPU, from a quick `nvidia-smi` inside the job (`srun
  --jobid=JOBID --overlap nvidia-smi`). No program memory on a GPU means
  nothing runs on it.
- After the job ends, job_usage, efficiency_summary and `seff` show core use
  from accounting. TRUBA's accounting does not record GPU use: ARF does not
  record GPUs at all, and ARF-ACC records how many, not how busy (checked).
  On ARF's GPU partitions the tools work out the GPUs from the cores (10 per
  GPU on akya-cuda, 20 on barbun-cuda), so a GPU job's low core use is not
  counted against it.
  The lines below log it. Put them after the #SBATCH lines. They write
  `gpu-usage-JOBID.csv` in the job's folder every 30 s, and print a summary
  at the end of the job's output; job_usage reads that file. submit_job adds
  them to GPU jobs. They see the GPUs of the job's first node only, and a bare
  `wait` in the script does not wait for them.

```bash
{rules.GPU_LOG_BLOCK}
```

<!-- section: files -->
## Files and storage

- /arf/home/$USER and /arf/scratch/$USER have a per-user quota (docs: 2 TB
  and 500,000 files; the quota tool or `myquota` shows the user's own). Home is
  not backed up. Scratch is for running jobs and its files are deleted
  periodically: copy results elsewhere.
- /tmp on compute nodes is local NVMe: fast, and emptied when the job ends.
- Do not install conda or pip environments into /arf: their many small files
  slow the shared file system for everyone. Use modules (`module avail`,
  `module load`) or the containers under /arf/sw/containers (miniconda3,
  gromacs, jupyter, openfoam, quantumcomp, ...) with apptainer.
- Keep file counts low: pack many small files into one archive.

<!-- section: policies -->
## Policies (docs)

- Accounts are personal; using someone else's account closes it.
- Run the applications given in the user's TRUBA application; others need a
  request to trubadestek@tubitak.gov.tr.
- Acknowledge TRUBA in every publication that uses its results.

<!-- section: mcp-tools -->
## With the truba MCP server

The tools cover ARF and, when the user set it up, ARF-ACC; their results say
which cluster each job or partition is on.

{_tool_table()}
"""


def section(name: str) -> str:
    """One section of the notes (see SECTIONS), or all of them."""
    text = build()
    if name in ("", "all"):
        return text
    if name not in SECTIONS:
        raise ValueError(f"No section {name!r}; choose from: {', '.join(SECTIONS)}")
    parts = re.split(r"<!-- section: ([a-z-]+) -->\n", text)
    found = dict(zip(parts[1::2], parts[2::2]))
    return found[name].strip() + "\n"


def markdown() -> str:
    """The notes without the section markers, for an AGENTS.md file."""
    return re.sub(r"<!-- section: [a-z-]+ -->\n", "", build())
