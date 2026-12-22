# Tutorial: ask an AI assistant about your TRUBA jobs

This tutorial is for TRUBA users who are new to Slurm or to AI assistants. In
about 15 minutes you connect an AI assistant (Claude Code here; Codex,
Antigravity and Gemini CLI work the same way) to your own TRUBA account. You
can then ask, in plain words, questions like:

* How many core-hours do I have left?
* Will this job script be accepted, and when would it start?
* Why is my job still waiting?
* What went wrong with my last job?
* Do my jobs reserve more cores than they use?

The assistant uses **truba-mcp**, a small program that runs on your computer and
looks things up on TRUBA over SSH, as you. It can only **look**. It does not
submit, cancel, delete or change anything, and it never logs in as root. When
you are ready to run a job, you submit it yourself. (Submitting through the
assistant can be turned on later, within limits you set; see
[MCP.md](MCP.md#submitting-and-cancelling-off-by-default).)

truba-mcp is an unofficial tool made by a TRUBA user, not by TRUBA. For the
full reference, see [MCP.md](MCP.md). Türkçesi: [TUTORIAL.tr.md](TUTORIAL.tr.md).

## 1. What you need

1. **A TRUBA account and the TRUBA VPN.** Connect the VPN on the computer you
   use. One VPN login works in one place at a time: if your connection drops
   every minute or so, the same VPN login is probably also connected on another
   computer or phone.
2. **SSH key login to a login node.** This must work without a password prompt
   (replace `USERNAME` with your TRUBA user name):

   ```bash
   ssh USERNAME@172.16.6.11
   ```

   If it asks for a password, create a key and copy it to TRUBA once:

   ```bash
   ssh-keygen -t ed25519            # press Enter to accept the defaults
   ssh-copy-id USERNAME@172.16.6.11 # asks for your TRUBA password one last time
   ```

3. **uv**, which downloads and runs truba-mcp:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

4. **Claude Code**, or another assistant that supports MCP servers: Codex,
   Antigravity (`agy`), Gemini CLI, Claude Desktop (see [MCP.md](MCP.md#install)
   for their commands).

## 2. Connect the assistant to TRUBA

Run this once, with your user name:

```bash
claude mcp add truba --scope user \
  -e TRUBA_HOST=USERNAME@172.16.6.11 \
  -- uvx --from git+https://github.com/sbilmis/truba-tools truba-mcp
```

Check it:

```bash
claude mcp list        # truba should say: ✔ Connected
```

Now start `claude` in any folder and ask:

> Am I connected to TRUBA?

The assistant answers with your user name, the login node, your default Slurm
account and the Slurm version. If it reports an error instead, see
[Troubleshooting](#6-troubleshooting).

Using Codex, Antigravity or Gemini CLI instead? Their commands are in
[MCP.md](MCP.md#install); everything below works the same.

**Optional: TRUBA's rules in your project folder.** Assistants know Slurm in
general, and TRUBA differs from it: exact cores per node, GPUs and cores
counted together, jobs that must run from `/arf/scratch`. With truba-mcp
connected they can read TRUBA's rules themselves. To give them the rules in a
folder where you write job scripts, even without truba-mcp, save them there
once:

```bash
uvx --from git+https://github.com/sbilmis/truba-tools truba-mcp agents-md > AGENTS.md
```

Codex and Antigravity read `AGENTS.md` by themselves. For Claude Code, add the
line `@AGENTS.md` to the folder's `CLAUDE.md`.

## 3. A first tour

Try these questions in order. You can word them any way you like, in English or
Turkish. The tool the assistant uses is in brackets.

**Your limits** (`quota`)

> How much of my TRUBA quota is left?

You get the core-hours used and left, how many cores your account may use at the
same time, your QOS, and your disk and file quota.

**The cluster now** (`partitions`)

> Which partitions are there, and how busy are they?

**Software** (`find_module`)

> Is GROMACS installed? Which versions?

Check this before you build a program yourself.

**Your files** (`list_files`, `read_file`)

> What is in my scratch folder?

The assistant can read text files in your home folder and in
`/arf/scratch/USERNAME`, nowhere else. It refuses SSH keys, passwords and shell
history.

## 4. Before you submit: check the job script

This is where the assistant helps most. Suppose you wrote this `md.slurm`:

```bash
#!/bin/bash
#SBATCH -p hamsi
#SBATCH -n 4
#SBATCH -t 5-00:00:00
module load gromacs
gmx mdrun -deffnm md
```

Ask:

> Check /arf/scratch/USERNAME/md/md.slurm before I submit it.

The assistant (`check_job_script`) checks it against TRUBA's rules and asks
Slurm whether it would accept the job, without submitting anything. For this
script it finds three problems:

* hamsi needs an exact node count, such as `--nodes=1` (`-N 1`): with no
  `--nodes`, TRUBA refuses the job even when the cores per node are right.
* hamsi accepts only 56 cores per node; this script asks for 4. Single-core
  jobs and quick tests belong on the debug partition.
* `--time=5-00:00:00` is over 3 days, the longest walltime on TRUBA, and it is
  not extended. Write checkpoints and chain jobs with `--dependency`.

Ask it to fix the script, or fix it yourself:

```bash
#!/bin/bash
#SBATCH -p hamsi
#SBATCH -N 1
#SBATCH --ntasks-per-node=56
#SBATCH -t 2-00:00:00
module load gromacs
gmx mdrun -deffnm md
```

Check it again. Now the answer is "accepted", with Slurm's estimate of when
the job would start and the latest time it would end. The estimate is Slurm's
guess for the queue as it is now: it changes as other jobs come and go. Small,
short jobs can start much sooner than estimated, because Slurm fits them into
gaps in the schedule. On 2026-12-22 one-minute test jobs started within a
minute on five of the seven partitions, against estimates of days to weeks.

### GPU jobs: cores and GPUs go together

On the GPU partitions TRUBA checks the cores and the GPUs of a job together:

| Partition | GPUs per node | Cores for each GPU | Accepted per node |
| --- | --- | --- | --- |
| akya-cuda | 4 | exactly 10 | 1 GPU + 10 cores, 2 + 20, 3 + 30, 4 + 40 |
| barbun-cuda | 2 | exactly 20 | 1 GPU + 20 cores, 2 + 40 |
| debug (has GPU nodes too) | up to 4 | any | for tests of up to 4 hours |

```bash
#!/bin/bash
#SBATCH -p akya-cuda
#SBATCH -N 1
#SBATCH --ntasks-per-node=10     # or: -n 1 with -c 10
#SBATCH --gres=gpu:1
#SBATCH -t 1-00:00:00
```

Things that look right but are refused:

* `--gpus=1` or `--gpus-per-task=1`: TRUBA counts GPUs only from
  `--gres=gpu:N` or `--gpus-per-node=N`, and treats the job as having no GPU.
* `--gres=gpu:v100:1`: TRUBA's GPUs have no type name; write `--gres=gpu:1`.
* `--cpus-per-gpu=10` on its own: TRUBA does not count it; the job has one
  core. Ask for the cores with `--ntasks-per-node` or `-c`.
* A GPU on hamsi, orfoz, barbun or smp: they have no GPUs.

Watch the memory too. Each core comes with at most 9500 MB on the GPU
partitions, so 1 GPU comes with at most about 92 GB on akya-cuda (10 cores)
and 185 GB on barbun-cuda (20 cores). A job that
asks for more (`--mem=200G`) is accepted, but Slurm then gives it more cores,
30 instead of 10, and charges for them; the node's other GPUs are left without
cores. If you need more memory, ask for more GPUs and cores together.
`check_job_script` warns about this and says how many cores the job would get.
The same holds on the other partitions, with their own memory per core.

When you are happy, submit it yourself from a TRUBA terminal:

```bash
cd /arf/scratch/USERNAME/md      # TRUBA jobs must run under /arf/scratch
sbatch md.slurm
```

## 5. After you submit

**Is it running?** (`my_jobs`)

> Show my jobs.

**Why is it waiting?** (`why_pending`)

> Why is job 1234567 still pending?

You get the reason in plain words, for example:

* *Priority*: waiting for its turn; higher-priority jobs are ahead.
* *Resources*: next in line, but the nodes it asked for are not free yet.
* *JobHeldUser*: held by you (`sbatch --hold`). At the moment TRUBA refuses
  `scontrol release` from users, so cancel it (`scancel 1234567`) and submit
  it again without `--hold`.
* An account limit (*AssocGrp...*): your account has reached one of its
  limits, such as the cores it may use at once. Ask about your quota to see
  which one.

**What happened?** (`read_file`, `job_history`, `job_efficiency`)

> Show me the last 50 lines of my job's output.

> Which of my jobs failed this week, and why?

> How efficiently did job 1234567 use its cores?

TRUBA warns users whose jobs use far fewer cores than they reserve, so the last
question is worth asking after every new kind of job. For all your recent jobs
at once (`efficiency_summary`):

> Are my jobs of the last month sized well?

You get the core-hours your jobs reserved but left idle, the jobs that wasted
the most first, and advice for each. Interactive sessions (Open OnDemand
Jupyter or MATLAB, `srun --pty bash`) often top the list: their cores stay
reserved while you read or type.

**How long do my jobs really wait?** (`wait_times`)

> How long did my jobs wait on each partition this month?

Slurm's start estimates are often far too pessimistic for small, short jobs;
your own history is a better guide.

**Where do the docs say...?** (`search_docs`: it searches docs.truba.gov.tr,
which it copies to your computer the first time and refreshes weekly, and the
`myquota` tips)

> Are my files in /arf/scratch deleted after some days?

If an answer misses, ask again in other words: the search matches words, so
"deleted" finds what "kept" does not. Much of the documentation is in Turkish,
and Turkish words find more. Parts of it are older than the rules TRUBA applies
now; where they differ, `check_job_script` has the current answer.

## 6. Troubleshooting

| The assistant says | What to do |
| --- | --- |
| Cannot reach the TRUBA login node. Is the TRUBA VPN connected? | Connect the VPN on this computer and ask again. |
| Calls work, then fail a minute later, again and again | Your VPN login is probably also connected somewhere else (another computer, a phone). Disconnect it there. |
| The login node closed the connection during login | A problem on that login node. Use another one: replace `172.16.6.11` with `172.16.6.12` (or .13 to .15) in the `claude mcp add` command. |
| SSH was refused: the key was not accepted | Step 1.2: set up the SSH key, then `ssh USERNAME@172.16.6.11` once from a terminal. |
| SSH does not know the host key | Run `ssh USERNAME@172.16.6.11` once from a terminal and answer `yes`. |
| No `truba` tools at all | Run `claude mcp list`; if `truba` is missing, repeat step 2 and restart Claude Code. |

To change a setting, remove the server and add it again:

```bash
claude mcp remove truba -s user
```

## What the assistant will not do

* Submit, cancel or change jobs, unless you turn that on (and then only
  within your limits, after the check, and with your approval for each one).
  It can write the `sbatch` or `scancel` command for you to run.
* Read files outside your home folder and `/arf/scratch/USERNAME`, or read SSH
  keys, password files and shell history.
* Log in as root, or as anyone but you.

truba-mcp is not an official TRUBA tool. For problems with your account or the
cluster, write to trubadestek@tubitak.gov.tr.
