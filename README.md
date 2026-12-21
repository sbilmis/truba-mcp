# truba-mcp

An [MCP](https://modelcontextprotocol.io/) server that lets an AI assistant
(Claude Code, Claude Desktop or any MCP client) answer questions about **your
own** TRUBA situation: your quota, why your job waits, when a job would start,
what a partition allows now. It also searches TRUBA documentation kept on
your computer.

New to this? Start with the [tutorial](TUTORIAL.md).

**Not an official TRUBA tool.** Provided as is, without any warranty. For
official help, write to trubadestek@tubitak.gov.tr.

## What it does and does not do

* It runs on **your computer** and connects to an ARF login node over SSH,
  **as your own user**. The TRUBA VPN must be connected.
* It **only reads**. It submits, cancels and changes nothing. Job scripts are
  checked with `sbatch --test-only`, which submits nothing.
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
| `my_jobs` | Your jobs in the queue, with reasons explained | `squeue` |
| `job_details` | Everything about one job, optionally its batch script | `scontrol show job`, `scontrol write batch_script` |
| `why_pending` | Why a job waits, in plain words, with its priority components | `squeue`, `sprio` |
| `job_history` | Recent jobs, filterable by state (FAILED, TIMEOUT, ...) | `sacct` |
| `job_efficiency` | How well a finished job used its cores and memory | `seff` |
| `partitions` | Partitions now: limits, idle and busy cores | `sinfo`, `scontrol show partition` |
| `check_job_script` | TRUBA rule check plus start and end estimate, nothing submitted | `sbatch --test-only` |
| `find_module` | Installed software modules matching a name | `module avail` |
| `list_files`, `read_file` | Folders and text files (job output, scripts) in home and scratch | `find`, `head`, `tail` |
| `search_docs` | Documentation search, on your computer only | local files |

## Install

You need [uv](https://docs.astral.sh/uv/) and an SSH key that logs you in to
the ARF login node without a password prompt. Log in once from a terminal
first (`ssh USERNAME@172.16.6.11`) so that SSH knows the host key.

Claude Code:

```bash
claude mcp add truba --scope user \
  -e TRUBA_HOST=USERNAME@172.16.6.11 \
  -- uvx --from git+https://github.com/sbilmis/truba-tools truba-mcp
```

Other MCP clients: run `uvx --from git+https://github.com/sbilmis/truba-tools truba-mcp`
as a stdio server, with the same environment variables.

## Settings

| Variable | Meaning |
| --- | --- |
| `TRUBA_HOST` | SSH destination: `USERNAME@172.16.6.11` or a `Host` alias from `~/.ssh/config`. Login nodes: 172.16.6.11 to 172.16.6.15. Default 172.16.6.11 |
| `TRUBA_DOCS` | Documentation to search: files, folders or glob patterns, separated by `:`. The `myquota` tips are always included |
| `TRUBA_DEFAULT_QOS` | QOS that `check_job_script` uses for its estimate when the call names none, e.g. `normal`. Useful when your account has a special QOS but you want the wait a regular user would see |
| `TRUBA_MCP_NO_MUX` | `1` opens a new SSH connection for every call. By default one connection is reused for 10 minutes |

For example, a local copy of the user documentation sources:

```bash
-e TRUBA_DOCS="$HOME/truba-docs/_sources:$HOME/notes/TRUBA_cluster_reference.md"
```

## Develop

```bash
uv sync
uv run pytest           # no cluster needed: Slurm commands are stubbed
uv run truba-mcp        # the server on stdio
```
