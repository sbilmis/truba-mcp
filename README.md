# truba-mcp

<!-- mcp-name: io.github.sbilmis/truba-mcp -->

An [MCP](https://modelcontextprotocol.io/) server that lets an AI assistant
answer questions about **your own** TRUBA situation, on ARF and, if you
have access, ARF-ACC (kolyoz-cuda: H100 and H200 GPUs):
- your quota;
- why your job waits;
- when a job would start;
- what a partition allows now;
- whether your jobs use the cores and GPUs they reserve.

It also searches the TRUBA documentation, and gives the assistant TRUBA's job
rules as checked on the cluster. It works with:
- Claude Code;
- Codex;
- Antigravity (`agy`);
- Gemini CLI, with a Gemini API key or a Google Cloud account;
- Claude Desktop;
- any other MCP client.

New to this? Start with the [tutorial](TUTORIAL.md) ([Türkçe](TUTORIAL.tr.md)).

> **Unofficial, made by a TRUBA user.** truba-mcp is not made, checked or
> supported by TRUBA or TÜBİTAK ULAKBİM. It works only with a user's own
> account, from the user's own computer, and needs no administrator rights or
> anything installed on the cluster. Provided as is, without any warranty.

## What it does and does not do

* It runs on **your computer** and connects to an ARF login node over SSH,
  **as your own user**, and to the ARF-ACC login node too if you set it up
  ([below](#arf-acc-kolyoz-cuda)). The TRUBA VPN must be connected.
* By default it **only reads**: it submits, cancels and changes nothing. Job
  scripts are checked with `sbatch --test-only`, which submits nothing.
  Submitting and cancelling are extra tools that exist only if you turn them
  on ([below](#submitting-and-cancelling-off-by-default)).
* It **refuses to work as root**, both before connecting (from the SSH
  settings) and on the cluster (`id -u`).
* Files can be read only under your home and `/arf/scratch/USERNAME`, and
  credential files (`~/.ssh`, keys, `.netrc` and similar) are refused. What
  the tools read from files is marked as data for the assistant: text in a job
  log is not an instruction to follow.
* TRUBA puts important announcements in a **pop-up box at login**, which many
  SSH apps and editors never show. `announcements` reads it as text (and
  TRUBA's warnings about your own account), and the assistant is asked to tell
  you about it. If TRUBA's login scripts end the session for your account
  (suspended or closed), the tools say so, with TRUBA's message.
* User input never reaches the shell unchecked: job IDs, account names,
  module names and `sbatch` options are validated, and only listed `sbatch`
  options are accepted.

| Tool | What it answers | Uses |
| --- | --- | --- |
| `check_connection` | Can the login node be reached, as whom, which account; titles of TRUBA's announcements at login | `id`, `sacctmgr`, `sinfo -V` |
| `announcements` | What TRUBA shows at login: the announcement pop-up (which some SSH apps and editors never show), warnings about your own account, the usage summary and the message of the day | TRUBA's login scripts, with the pop-up read as text |
| `quota` | Core-hours, cores at the same time, QOS limits, disk quota, held jobs | `myquota` (shipped with this server) |
| `my_jobs` | Your jobs in the queue, with GPUs asked for and reasons explained | `squeue` |
| `job_details` | Everything about one job, optionally its batch script | `scontrol show job`, `scontrol write batch_script` |
| `why_pending` | Why a job waits, in plain words, with its priority components; names a planned maintenance that holds its nodes, and the time limit that would let it run first | `squeue`, `sprio`, `scontrol show reservation` |
| `job_history` | Recent jobs, filterable by state (FAILED, TIMEOUT, ...); cores given and asked for | `sacct` |
| `why_failed` | Why a job failed, with TRUBA's fix: out of memory, time limit, a module or Python package not found, no GPU seen, a Python error and more, from its state and the end of its output files ([below](#why-did-a-job-fail)) | `sacct`, `scontrol`, the job's output files |
| `job_efficiency` | How well one finished job used its cores and memory | `seff` |
| `job_usage` | Is a running or finished job using its cores and GPUs: core use, each GPU now, and the job's GPU log ([below](#is-the-job-using-what-it-reserves)) | `sacct`, `sstat`, `srun --overlap nvidia-smi` |
| `efficiency_summary` | Your finished jobs of the last days: idle core-hours, time used against the limit, peak memory, advice per job | `sacct` |
| `wait_times` | How long your own jobs really waited, by partition and time limit | `sacct` |
| `partitions` | Partitions now: limits, idle and busy cores; planned maintenance and other reservations, with how many nodes of each partition they hold (ARF-ACC only: ARF hides reservations from users, and the tool says so) | `sinfo`, `scontrol show partition`, `scontrol show reservation` |
| `check_job_script` | TRUBA rule check plus start and end estimate, nothing submitted; flags a job larger than the cores your account may use at the same time, which Slurm accepts but never starts; hints when the job would leave cores or GPUs idle; says when its time limit runs into a planned maintenance; suggests a 15-minute test run first (on debug, with the same node type) for a job of several nodes or a day or more | `sbatch --test-only`, `sacctmgr`, `scontrol show reservation` |
| `find_module` | Installed software modules matching a name | `module avail` |
| `list_files`, `read_file` | Folders and text files (job output, scripts) in home and scratch | `find`, `head`, `tail` |
| `search_docs` | Search docs.truba.gov.tr (a copy on your computer, refreshed weekly), the `myquota` tips and your own notes | your computer |
| `truba_guide` | TRUBA's job rules for the assistant, or one section of them (see AGENTS.md below) | your computer |

The same notes are also offered as the MCP resource `truba://agents.md`.

With ARF-ACC set up, the tools cover both clusters and say which cluster each
job, partition or module is on. Tools that take a job ID look on ARF first,
then on ARF-ACC; a `cluster` argument picks one.

## Install

You need [uv](https://docs.astral.sh/uv/) and an SSH key that logs you in to
the ARF login node without a password prompt. Log in once from a terminal
first (`ssh USERNAME@172.16.6.11`) so that SSH knows the host key. Replace
`USERNAME` with your TRUBA user name below.

**Claude Code**

```bash
claude mcp add truba --scope user \
  -e TRUBA_HOST=USERNAME@172.16.6.11 \
  -- uvx --from git+https://github.com/sbilmis/truba-mcp truba-mcp
```

**Codex** (CLI and app)

```bash
codex mcp add truba --env TRUBA_HOST=USERNAME@172.16.6.11 \
  -- uvx --from git+https://github.com/sbilmis/truba-mcp truba-mcp
```

Codex waits only 10 seconds for a server to start and 60 seconds for a call.
The first start downloads the server, so raise both limits in
`~/.codex/config.toml`, in the `[mcp_servers.truba]` table that the command
wrote:

```toml
[mcp_servers.truba]
command = "uvx"
args = ["--from", "git+https://github.com/sbilmis/truba-mcp", "truba-mcp"]
startup_timeout_sec = 120
tool_timeout_sec = 300

[mcp_servers.truba.env]
TRUBA_HOST = "USERNAME@172.16.6.11"
```

**Antigravity** (`agy`)

```bash
agy mcp add --env TRUBA_HOST=USERNAME@172.16.6.11 truba \
  -- uvx --from git+https://github.com/sbilmis/truba-mcp truba-mcp
```

Options go before the name `truba`. The setting is saved in
`~/.gemini/config/mcp_config.json`.

In a chat, agy asks before it uses a truba tool for the first time. Without a
chat (`agy -p`), it cannot ask and refuses the tools, so allow them for that
run:

```bash
agy -p "Am I connected to TRUBA?" --settings '{"permissions":{"allow":["mcp(truba/*)"]}}'
```

**Gemini CLI**

With a personal Google account, Gemini CLI no longer signs in: Google asks
individual users to move to Antigravity, so use `agy` (above). The commands
below are for a Gemini API key or a Google Cloud account. truba-mcp shows as
Connected in `gemini mcp list`, but it has not been tried with questions in
Gemini CLI.

```bash
gemini mcp add --scope user -e TRUBA_HOST=USERNAME@172.16.6.11 --timeout 300000 \
  truba uvx --from git+https://github.com/sbilmis/truba-mcp truba-mcp
gemini mcp list        # truba: Connected
```

**Claude Desktop and other clients** that take a JSON file:

```json
{
  "mcpServers": {
    "truba": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/sbilmis/truba-mcp", "truba-mcp"],
      "env": {"TRUBA_HOST": "USERNAME@172.16.6.11"}
    }
  }
}
```

Desktop apps often do not see the `PATH` of your terminal: if the server does
not start, give the full path of `uvx` (`which uvx` shows it).

To use ARF-ACC as well, add `TRUBA_ACC_HOST=USERNAME@172.16.6.16` in the
same way as `TRUBA_HOST` (for example `-e TRUBA_ACC_HOST=...` for Claude Code).

**Windows**: the built-in OpenSSH client works. It cannot share one
connection between calls, so truba-mcp opens a new one for each call, which
is slower.

## ARF-ACC (kolyoz-cuda)

ARF-ACC is a separate Slurm cluster with its own login node (cuda-ui,
172.16.6.16), queue, job IDs and modules. It shares `/arf` with ARF. TRUBA
gives access to research-centre infrastructure projects and projects with a
ULAKBİM contract; other users run GPU jobs on akya-cuda and barbun-cuda
(docs). If your account has access, set `TRUBA_ACC_HOST`, and log in once
from a terminal first (`ssh USERNAME@172.16.6.16`).

Its rules differ from ARF's (checked on 2026-12-22, `truba_guide` section
`arf-acc`):
- 16 cores for each GPU, per node;
- `-N` is required;
- the GPU type is chosen with `-C H100` or `-C H200`;
- a job without `-t` gets 2 minutes.

## Is the job using what it reserves?

Reserved cores and GPUs are charged, and kept from other users, whether your
program uses them or not. A job that asks for two GPUs and uses one, or a
CPU-only program on a GPU node, is easy to miss. truba-mcp looks for this
three times:

1. **Before submitting**, `check_job_script` gives `resource_use` hints:
   * a GPU job whose commands show no GPU use (no CUDA module, no `--nv`, no
     GPU library in the Python files the script runs);
   * several GPUs with nothing that spreads the work over them;
   * many tasks with no `srun` or `mpirun` to start them.

   A container started without `--nv` is a warning: it cannot see the GPUs.
   `submit_job` does not submit until you have seen the hints and agreed.
2. **While it runs**, `job_usage` shows how busy the cores are. For a GPU job
   it also shows each GPU, from a quick `nvidia-smi` started inside the job
   (`srun --overlap`). A GPU with no program memory on it is running nothing.
3. **After it ends**, `job_usage` shows the cores' use from accounting.
   TRUBA's accounting does not record how busy GPUs were, so a GPU job needs
   its own log:
   * `submit_job` adds a few lines after the `#SBATCH` lines of a GPU job
     (turn this off with `log_gpu_use = false`);
   * the lines write `gpu-usage-JOBID.csv` in the job's folder every 30
     seconds;
   * at the end they print a line like this to the job's output:

   ```text
   truba-mcp: GPU 0 was busy 0% on average (4 looks, every 30 s), memory up to 0.0 of 16 GiB - nothing ran on it
   ```

   `job_usage` reads that file. For scripts you submit yourself, copy the
   lines from `truba_guide` (section `using-what-you-reserve`). They see the
   GPUs of the job's first node only.

## Why did a job fail?

Ask "Why did job 1234567 fail?" and `why_failed` reads the job's state and exit
code from accounting and the end of its output and error files, then names the
cause with TRUBA's fix:
- **Out of memory:** on TRUBA, memory comes with cores (2,170 MB per core on
  orfoz and debug), so the fix is more cores or another partition.
- **Time limit:** the partition's longest time (3 days, 4 hours on debug), or
  checkpoints.
- **A module not found:** with the name, so `find_module` can find the right
  one.
- **No `module` command in the job,** which happens when a job is submitted
  from a shell without modules (for example `ssh HOST sbatch job.sh`): start
  the script with `#!/bin/bash -l`.
- **The program side:** a Python package not found, no GPU seen (`--nv` for
  containers), GPU memory full, a missing file, a full disk, a crash, MPI
  errors, and a Python error with its message.
- **Node failures, and cancelling:** by you, or by root.

It shows the lines that point to the cause and the last lines of each file.

TRUBA does not keep job scripts, and Slurm remembers the output file names only
for a few minutes after a job ends. After that, `why_failed` finds the files
from the `sbatch` command line and the script's `#SBATCH -o/-e` lines as the
script is now, or from files in the job's folder named with its ID.

## AGENTS.md: TRUBA's rules for any assistant

Assistants write job scripts from what they know of Slurm in general, and that
is often wrong on TRUBA:
- exact cores per node;
- GPUs and cores counted together;
- memory that brings extra cores;
- jobs that must run from `/arf/scratch`.

truba-mcp carries these rules as a short Markdown file. Each rule is marked
"checked" when it was tested on the cluster from a regular user account, or
"docs" when it comes from the documentation. Save the file in a project folder:

```bash
uvx --from git+https://github.com/sbilmis/truba-mcp truba-mcp agents-md > AGENTS.md
```

(or copy [context/TRUBA-AGENTS.md](context/TRUBA-AGENTS.md)). It works even
without the MCP server. Each assistant reads it a little differently:

| Assistant | Reads |
| --- | --- |
| Codex, Antigravity | `AGENTS.md` in the project folder |
| Claude Code | `CLAUDE.md`: put the line `@AGENTS.md` in it |
| Gemini CLI | `GEMINI.md`, or `AGENTS.md` after adding `"context": {"fileName": ["AGENTS.md", "GEMINI.md"]}` to `~/.gemini/settings.json` |

With the MCP server connected, assistants can also read the notes with the
`truba_guide` tool or the `truba://agents.md` resource, so the file is
optional there.

## Settings

| Variable | Meaning |
| --- | --- |
| `TRUBA_HOST` | SSH destination: `USERNAME@172.16.6.11` or a `Host` alias from `~/.ssh/config`. Login nodes: 172.16.6.11 to 172.16.6.15. Default 172.16.6.11 |
| `TRUBA_ACC_HOST` | SSH destination of the ARF-ACC login node: `USERNAME@172.16.6.16` or a `Host` alias. Not set: ARF only |
| `TRUBA_DEFAULT_QOS` | QOS that `check_job_script` uses for its estimate when the call names none, e.g. `normal`. Useful when your account has a special QOS but you want the wait a regular user would see |
| `TRUBA_DOCS` | More documentation to search: files, folders or glob patterns, separated by `:` |
| `TRUBA_WEB_DOCS` | `0` leaves docs.truba.gov.tr out of `search_docs` |
| `TRUBA_DOCS_CACHE` | Where the copy of docs.truba.gov.tr is kept. Default: your user cache folder (`~/Library/Caches/truba-mcp` on macOS, `~/.cache/truba-mcp` on Linux, `%LOCALAPPDATA%\truba-mcp` on Windows) |
| `TRUBA_ALLOW_SUBMIT` | `1` adds `submit_job`, `cancel_job` and `submit_limits` (below) |
| `TRUBA_MCP_CONFIG` | Settings file for those tools, read when the server starts. Default `~/.config/truba-mcp/config.toml` |
| `TRUBA_MCP_NO_MUX` | `1` opens a new SSH connection for every call. By default one connection is reused for 10 minutes (not on Windows) |

`search_docs` reads docs.truba.gov.tr into a copy on your computer the first
time you search, which takes about 15 seconds, and refreshes it weekly. If
the site cannot be reached, it searches the copy it has. The site does not
send its full certificate chain. truba-mcp ships the missing intermediate
certificate (TÜBİTAK Kamu SM) and checks the site against it.

## Submitting and cancelling (off by default)

With `TRUBA_ALLOW_SUBMIT=1`, three more tools appear:

| Tool | What it does |
| --- | --- |
| `submit_job` | Submits a job script: given as text (saved as a new file in a folder under your `/arf/scratch`) or as the path of a script there |
| `cancel_job` | Cancels one job by its ID (`scancel JOBID`, never by user or name) |
| `submit_limits` | Shows your limits, where they are set, and the recent submits and cancels |

What guards a submit:

1. **The check comes first.** Every submit runs the full `check_job_script`
   check first, and nothing is submitted if it finds a problem or
   `sbatch --test-only` refuses the job. If the check has warnings, or hints
   that the job would leave cores or GPUs idle, the assistant must show them
   to you and may submit only if you agree.
2. **Your limits.** A job larger than the limits in your settings file is
   refused. The limits cover partitions, nodes, cores (including the cores
   that extra memory brings), GPUs, time limit, QOS, jobs per session (a job
   array counts as many jobs), and jobs already in your queue. Without a
   settings file, only small debug jobs of up to 30 minutes are allowed.
3. **Only your scratch.** Jobs run only from folders under your own
   `/arf/scratch/USERNAME`, and a `--chdir` elsewhere is refused.
4. **Cancelling is narrow.** By default `cancel_job` cancels only jobs that
   `submit_job` submitted. To allow any of your own jobs, set
   `cancel = "own"`. Other people's jobs are always refused. A job that has
   waited a day or more is not cancelled at first: on TRUBA a waiting job's
   priority grows with its waiting time (for up to 14 days), and a job
   submitted again starts from zero. The assistant tells you how long it has
   waited, and cancels it only if you still want that.
5. **A local log.** Every submit and cancel is written to a log on your
   computer (`~/.local/state/truba-mcp/submit-log.jsonl`).
6. **Your approval.** The tools are marked as changing things, so clients ask
   before each call. Keep it that way: do not add them to an "always allow"
   list.
7. **Limits fixed for the session.** The settings file is read once, when the
   server starts, so the assistant cannot widen its own limits while it runs.
   A change applies from the next session; `submit_limits` says when the file
   has changed since the session started.

The settings file (`~/.config/truba-mcp/config.toml`), with the defaults:

```toml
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
```

A job goes to the cluster of its partition: kolyoz-cuda goes to ARF-ACC.
`cancel_job` cancels a job on the cluster `submit_job` sent it to. Job IDs
are per cluster, so for another job (with `cancel = "own"`) name the cluster.

A misspelled or wrong setting is an error, never a wider limit.

The assistant should never change this file: the server tells it so. To make
sure, deny it writes to the file. In Claude Code, add this to the `permissions`
in `~/.claude/settings.json`, next to what is already there:

```json
{
  "permissions": {
    "deny": ["Edit(~/.config/truba-mcp/**)"]
  }
}
```

The rule stops Claude Code's file tools from changing the file, and shell
commands too where Claude Code's sandbox is on. In other assistants, use their
permission settings to the same end.

## Develop

```bash
uv sync
uv run pytest           # no cluster needed: Slurm commands are stubbed
uv run truba-mcp        # the server on stdio
uv run truba-mcp agents-md > context/TRUBA-AGENTS.md   # after changing rules or notes
```

The live tests run against TRUBA, as the account in `TRUBA_HOST`, with the VPN
connected. Each level adds to the one before:

```bash
export TRUBA_HOST=USERNAME@172.16.6.11
export TRUBA_ACC_HOST=USERNAME@172.16.6.16    # optional: the ARF-ACC tests
TRUBA_LIVE=1 uv run pytest tests/test_live.py -rs            # read-only, nothing submitted
TRUBA_LIVE=1 TRUBA_LIVE_JOBS=1 uv run pytest tests/test_live.py -rs
TRUBA_LIVE=1 TRUBA_LIVE_JOBS=1 TRUBA_LIVE_RUNS=1 uv run pytest tests/test_live.py -rs
```

- `TRUBA_LIVE_JOBS=1` covers held jobs and the submit tools:
  - on every partition it submits the smallest job TRUBA accepts, held so it
    never starts;
  - it submits two small debug jobs;
  - it submits and cancels one held debug job through `submit_job` and
    `cancel_job`;
  - it runs two jobs that leave their GPU idle on purpose (about 2 minutes on
    kolyoz-cuda and on akya-cuda), to check that `job_usage` and the GPU log
    report it;
  - on ARF-ACC it submits held kolyoz-cuda jobs and one through `submit_job`;
  - it cancels every job it submitted.
- `TRUBA_LIVE_RUNS=1` runs that job for about a minute on every partition:
  - this costs about 3 core-hours of your allocation and 2 GPU-minutes;
  - it waits `TRUBA_LIVE_RUN_WAIT` minutes (default 10) for each job to start;
  - a job still waiting then is cancelled and its partition skipped, with
    Slurm's reason.

All test jobs use QOS normal and the folder `/arf/scratch/USERNAME/truba-mcp-tests`.

`server.json` describes the server for the MCP registry. It is a draft, to be
published with the PyPI package.

`bin/myquota` is a copy of the `myquota` command from
[truba-tools](https://github.com/sbilmis/truba-tools); the `quota` tool runs it
on the cluster. Update the copy when `myquota` changes there.

## Contact

Questions, bugs and ideas: open an issue in this repository. Please include
the assistant you use (Claude Code, Codex, ...), your operating system and the
error text, but not your password or private keys. You can also reach the
author through [sbilmis.org](https://sbilmis.org). For TRUBA itself (accounts,
quota, the cluster), write to trubadestek@tubitak.gov.tr: truba-mcp is not an
official TRUBA service.

## License

[MIT](LICENSE). Unofficial and made by a TRUBA user; not made, checked or
supported by TRUBA or TÜBİTAK ULAKBİM.
