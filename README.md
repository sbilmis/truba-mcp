# truba-mcp

<!-- mcp-name: io.github.sbilmis/truba-mcp -->

An [MCP](https://modelcontextprotocol.io/) server that lets an AI assistant
answer questions about **your own** TRUBA situation:
- your quota;
- why your job waits;
- when a job would start;
- what a partition allows now;
- how well your jobs use what they reserve.

It also searches the TRUBA documentation, and gives the assistant TRUBA's job
rules as checked on the cluster. It works with:
- Claude Code;
- Codex;
- Antigravity (`agy`);
- Gemini CLI;
- Claude Desktop;
- any other MCP client.

New to this? Start with the [tutorial](TUTORIAL.md) ([Türkçe](TUTORIAL.tr.md)).

> **Unofficial, made by a TRUBA user.** truba-mcp is not made, checked or
> supported by TRUBA or TÜBİTAK ULAKBİM. It works only with a user's own
> account, from the user's own computer, and needs no administrator rights or
> anything installed on the cluster. Provided as is, without any warranty.
> For official help, write to trubadestek@tubitak.gov.tr.

## What it does and does not do

* It runs on **your computer** and connects to an ARF login node over SSH,
  **as your own user**. The TRUBA VPN must be connected.
* By default it **only reads**: it submits, cancels and changes nothing. Job
  scripts are checked with `sbatch --test-only`, which submits nothing.
  Submitting and cancelling are extra tools that exist only if you turn them
  on ([below](#submitting-and-cancelling-off-by-default)).
* It **refuses to work as root**, both before connecting (from the SSH
  settings) and on the cluster (`id -u`).
* Files can be read only under your home and `/arf/scratch/USERNAME`, and
  credential files (`~/.ssh`, keys, `.netrc` and similar) are refused.
* User input never reaches the shell unchecked: job IDs, account names,
  module names and `sbatch` options are validated, and only listed `sbatch`
  options are accepted.

| Tool | What it answers | Uses |
| --- | --- | --- |
| `check_connection` | Can the login node be reached, as whom, which account | `id`, `sacctmgr`, `sinfo -V` |
| `quota` | Core-hours, cores at the same time, QOS limits, disk quota, held jobs | `myquota` (shipped with this server) |
| `my_jobs` | Your jobs in the queue, with GPUs asked for and reasons explained | `squeue` |
| `job_details` | Everything about one job, optionally its batch script | `scontrol show job`, `scontrol write batch_script` |
| `why_pending` | Why a job waits, in plain words, with its priority components | `squeue`, `sprio` |
| `job_history` | Recent jobs, filterable by state (FAILED, TIMEOUT, ...); cores given and asked for | `sacct` |
| `job_efficiency` | How well one finished job used its cores and memory | `seff` |
| `efficiency_summary` | Your finished jobs of the last days: idle core-hours, time used against the limit, peak memory, advice per job | `sacct` |
| `wait_times` | How long your own jobs really waited, by partition and time limit | `sacct` |
| `partitions` | Partitions now: limits, idle and busy cores | `sinfo`, `scontrol show partition` |
| `check_job_script` | TRUBA rule check plus start and end estimate, nothing submitted | `sbatch --test-only` |
| `find_module` | Installed software modules matching a name | `module avail` |
| `list_files`, `read_file` | Folders and text files (job output, scripts) in home and scratch | `find`, `head`, `tail` |
| `search_docs` | Search docs.truba.gov.tr (a copy on your computer, refreshed weekly), the `myquota` tips and your own notes | your computer |
| `truba_guide` | TRUBA's job rules for the assistant, or one section of them (see AGENTS.md below) | your computer |

The same notes are also offered as the MCP resource `truba://agents.md`.

## Install

You need [uv](https://docs.astral.sh/uv/) and an SSH key that logs you in to
the ARF login node without a password prompt. Log in once from a terminal
first (`ssh USERNAME@172.16.6.11`) so that SSH knows the host key. Replace
`USERNAME` with your TRUBA user name below.

**Claude Code**

```bash
claude mcp add truba --scope user \
  -e TRUBA_HOST=USERNAME@172.16.6.11 \
  -- uvx --from git+https://github.com/sbilmis/truba-tools truba-mcp
```

**Codex** (CLI and app)

```bash
codex mcp add truba --env TRUBA_HOST=USERNAME@172.16.6.11 \
  -- uvx --from git+https://github.com/sbilmis/truba-tools truba-mcp
```

Codex waits only 10 seconds for a server to start and 60 seconds for a call.
The first start downloads the server, so raise both limits in
`~/.codex/config.toml`, in the `[mcp_servers.truba]` table that the command
wrote:

```toml
[mcp_servers.truba]
command = "uvx"
args = ["--from", "git+https://github.com/sbilmis/truba-tools", "truba-mcp"]
startup_timeout_sec = 120
tool_timeout_sec = 300

[mcp_servers.truba.env]
TRUBA_HOST = "USERNAME@172.16.6.11"
```

**Antigravity** (`agy`)

```bash
agy mcp add --env TRUBA_HOST=USERNAME@172.16.6.11 truba \
  -- uvx --from git+https://github.com/sbilmis/truba-tools truba-mcp
```

Options go before the name `truba`. The setting is saved in
`~/.gemini/config/mcp_config.json`.

**Gemini CLI**

```bash
gemini mcp add --scope user -e TRUBA_HOST=USERNAME@172.16.6.11 --timeout 300000 \
  truba uvx --from git+https://github.com/sbilmis/truba-tools truba-mcp
gemini mcp list        # truba: Connected
```

**Claude Desktop and other clients** that take a JSON file:

```json
{
  "mcpServers": {
    "truba": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/sbilmis/truba-tools", "truba-mcp"],
      "env": {"TRUBA_HOST": "USERNAME@172.16.6.11"}
    }
  }
}
```

Desktop apps often do not see the `PATH` of your terminal: if the server does
not start, give the full path of `uvx` (`which uvx` shows it).

**Windows**: the built-in OpenSSH client works. It cannot share one
connection between calls, so truba-mcp opens a new one for each call, which
is slower.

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
uvx --from git+https://github.com/sbilmis/truba-tools truba-mcp agents-md > AGENTS.md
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
| `TRUBA_DEFAULT_QOS` | QOS that `check_job_script` uses for its estimate when the call names none, e.g. `normal`. Useful when your account has a special QOS but you want the wait a regular user would see |
| `TRUBA_DOCS` | More documentation to search: files, folders or glob patterns, separated by `:` |
| `TRUBA_WEB_DOCS` | `0` leaves docs.truba.gov.tr out of `search_docs` |
| `TRUBA_DOCS_CACHE` | Where the copy of docs.truba.gov.tr is kept. Default: your user cache folder (`~/Library/Caches/truba-mcp` on macOS, `~/.cache/truba-mcp` on Linux, `%LOCALAPPDATA%\truba-mcp` on Windows) |
| `TRUBA_ALLOW_SUBMIT` | `1` adds `submit_job`, `cancel_job` and `submit_limits` (below) |
| `TRUBA_MCP_CONFIG` | Settings file for those tools. Default `~/.config/truba-mcp/config.toml` |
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
   `sbatch --test-only` refuses the job. If the check has warnings, the
   assistant must show them to you and may submit only if you agree.
2. **Your limits.** A job larger than the limits in your settings file is
   refused. The limits cover partitions, nodes, cores (including the cores
   that extra memory brings), GPUs, time limit, QOS, jobs per session (a job
   array counts as many jobs), and jobs already in your queue. Without a
   settings file, only small debug jobs of up to 30 minutes are allowed.
3. **Only your scratch.** Jobs run only from folders under your own
   `/arf/scratch/USERNAME`, and a `--chdir` elsewhere is refused.
4. **Cancelling is narrow.** By default `cancel_job` cancels only jobs that
   `submit_job` submitted. To allow any of your own jobs, set
   `cancel = "own"`. Other people's jobs are always refused.
5. **A local log.** Every submit and cancel is written to a log on your
   computer (`~/.local/state/truba-mcp/submit-log.jsonl`).
6. **Your approval.** The tools are marked as changing things, so clients ask
   before each call. Keep it that way: do not add them to an "always allow"
   list.

The settings file (`~/.config/truba-mcp/config.toml`), with the defaults:

```toml
[submit]
partitions = ["debug"]          # e.g. ["debug", "hamsi", "orfoz"]
max_nodes = 1
max_cores = 56                  # per job, all nodes together
max_gpus = 0                    # per job, all nodes together
max_time = "00:30:00"           # longest time limit a job may ask for
max_jobs_per_session = 3        # submits while one MCP session runs
max_jobs_in_queue = 10          # refuse when you already have this many queued
qos = ["normal"]                # QOS a job may name; the first is used by default
cancel = "submitted-here"       # or "own": any of your jobs
```

A misspelled or wrong setting is an error, never a wider limit.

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
  - it cancels every job it submitted.
- `TRUBA_LIVE_RUNS=1` runs that job for about a minute on every partition:
  - this costs about 3 core-hours of your allocation and 2 GPU-minutes;
  - it waits `TRUBA_LIVE_RUN_WAIT` minutes (default 10) for each job to start;
  - a job still waiting then is cancelled and its partition skipped, with
    Slurm's reason.

All test jobs use QOS normal and the folder `/arf/scratch/USERNAME/truba-mcp-tests`.

`server.json` describes the server for the MCP registry. It is a draft, to be
published with the PyPI package.
