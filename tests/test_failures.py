"""why_failed's parts, offline: finding a job's output files from its sbatch
command line and script, and naming the cause from its state, exit code and
the end of its output."""

import pytest

from truba_mcp import failures, rules


def row(**kw):
    base = {"job_id": "7300001", "job_id_raw": "7300001", "name": "train", "state": "FAILED",
            "exit_code": "1:0", "derived_exit_code": "0:0", "partition": "orfoz",
            "alloc_cpus": "56", "nodes": "1",
            "alloc_tres": "billing=56,cpu=56,mem=121520M,node=1", "max_rss": "",
            "elapsed_s": "600", "timelimit_min": "60", "node_list": "orfoz12",
            "start": "2026-12-25T10:00:00", "end": "2026-12-25T10:10:00",
            "workdir": "/arf/scratch/tester/run", "submit_line": "sbatch job.sh"}
    return {**base, **kw}


def step(name="batch", **kw):
    return row(job_id=f"7300001.{name}", name=name, alloc_tres="cpu=56,mem=121520M,node=1",
               submit_line="", **kw)


def diagnose(job=None, steps=(), logs=None, uid="1029"):
    return failures.diagnose([job or row(), *steps], logs or {}, uid)


# --- where the output went --------------------------------------------------------

@pytest.mark.parametrize("line, opts, script", [
    ("sbatch job.sh", {}, "job.sh"),
    ("sbatch --qos=normal -p debug -o out-%j.txt train.slurm input.dat",
     {"qos": "normal", "partition": "debug", "output": "out-%j.txt"}, "train.slurm"),
    ("sbatch -J name --hold --exclusive run.sh", {"job-name": "name", "hold": "",
                                                  "exclusive": ""}, "run.sh"),
    ("/usr/bin/sbatch -N1 --time 01:00:00 -eerr.txt a.sh", {"nodes": "1", "time": "01:00:00",
                                                           "error": "err.txt"}, "a.sh"),
    ('sbatch --wrap "python x.py" -o w.out', {"wrap": "python x.py", "output": "w.out"}, None),
    ("sbatch -p debug", {"partition": "debug"}, None),
    ("sbatch --array=1-4 -e 'err %A_%a.txt' 'my job.sh'",
     {"array": "1-4", "error": "err %A_%a.txt"}, "my job.sh"),
    ("sbatch -v job.sh", {}, "job.sh"),
])
def test_the_sbatch_command_line(line, opts, script):
    assert failures.submit_line(line) == (opts, script)


@pytest.mark.parametrize("nodes, first", [("orfoz12", "orfoz12"), ("orfoz[12-13,15]", "orfoz12"),
                                          ("hamsi[003,7]", "hamsi003"), ("a1,b2", "a1"),
                                          ("None assigned", ""), ("", "")])
def test_first_node(nodes, first):
    assert failures.first_node(nodes) == first


def test_file_name_patterns():
    job = row(node_list="orfoz[12-13]")
    assert failures.expand("%x-%j.out", job, "tester") == "train-7300001.out"
    assert failures.expand("%u/%N_%%_%10j", job, "tester") == "tester/orfoz12_%_0007300001"
    task = row(job_id="7300000_4", job_id_raw="7300005")
    assert failures.expand("slurm-%A_%a.out", task, "u") == "slurm-7300000_4.out"
    assert failures.expand("%j", task, "u") == "7300005"


def test_output_files_follow_sbatch():
    job = row()
    wd = "/arf/scratch/tester/run"
    assert failures.output_files(job, "u", {}, {}) == (f"{wd}/slurm-7300001.out",) * 2
    assert failures.output_files(job, "u", {}, {"output": "o-%j.txt", "error": "e-%j.txt"}) == (
        f"{wd}/o-7300001.txt", f"{wd}/e-7300001.txt")
    # The command line wins; --error alone leaves the output at Slurm's default.
    assert failures.output_files(job, "u", {"output": "/abs/%x.out"}, {"output": "o.txt"}) == (
        "/abs/train.out", "/abs/train.out")
    assert failures.output_files(job, "u", {"error": "e.txt"}, {}) == (
        f"{wd}/slurm-7300001.out", f"{wd}/e.txt")
    task = row(job_id="7300000_4", job_id_raw="7300005")
    assert failures.output_files(task, "u", {}, {})[0] == f"{wd}/slurm-7300000_4.out"


def test_script_directives_give_the_files():
    script = "#!/bin/bash\n#SBATCH -J x\n#SBATCH --output=logs/%x.%j.out\n#SBATCH -e logs/%x.err\necho\n"
    out, err = failures.output_files(row(name="x"), "u", {}, rules.parse_directives(script))
    assert (out, err) == ("/arf/scratch/tester/run/logs/x.7300001.out",
                          "/arf/scratch/tester/run/logs/x.err")


# --- the cause ------------------------------------------------------------------------

def test_out_of_memory_from_the_state():
    r = diagnose(row(state="OUT_OF_MEMORY", exit_code="0:125"),
                 [step(state="OUT_OF_MEMORY", exit_code="0:125", max_rss="118G")])
    assert r["cause"] == "out_of_memory"
    assert "118.0 GB" in r["explanation"] and "118.7 GB per node" in r["explanation"]
    assert "2,170 MB" in r["fix"][0] and "56 cores per node give 118.7 GB" in r["fix"][0]
    assert "barbun (9,500 MB) or smp (17,000 MB)" in r["fix"][0]
    assert r["steps_that_did_not_complete"] == [{"step": "batch", "name": "batch",
                                                 "state": "OUT_OF_MEMORY",
                                                 "exit_code": "0:125"}]


def test_out_of_memory_in_a_step_of_a_completed_job():
    log = {"/x/slurm.out": "slurmstepd: error: Detected 1 oom_kill event in StepId=7300001.0. "
                           "Some of the step tasks have been OOM Killed.\n"}
    r = diagnose(row(state="COMPLETED", exit_code="0:0"), logs=log)
    assert r["cause"] == "out_of_memory"
    assert r["explanation"].startswith("Slurm says the job completed")
    assert r["evidence"][0]["file"] == "/x/slurm.out"


@pytest.mark.parametrize("partition, limit, longest", [("orfoz", "60", "3 days"),
                                                       ("debug", "30", "4 hours")])
def test_time_limit(partition, limit, longest):
    r = diagnose(row(state="TIMEOUT", exit_code="0:0", partition=partition,
                     timelimit_min=limit, elapsed_s=str(int(limit) * 60)),
                 logs={"/x/e": "slurmstepd: error: *** JOB 7300001 ON orfoz12 CANCELLED AT "
                               "2026-12-25T11:00:00 DUE TO TIME LIMIT ***"})
    assert r["cause"] == "time_limit"
    assert f"up to {longest} on {partition}" in r["fix"][0]
    assert "checkpoints" in r["fix"][-1]


def test_time_limit_already_at_the_longest():
    r = diagnose(row(state="TIMEOUT", timelimit_min=str(3 * 24 * 60)))
    assert len(r["fix"]) == 1 and "checkpoints" in r["fix"][0]


def test_node_failure_and_preemption():
    assert diagnose(row(state="NODE_FAIL", exit_code="0:0"))["cause"] == "node_failure"
    assert diagnose(row(state="PREEMPTED"))["cause"] == "preempted"


@pytest.mark.parametrize("state, start, cause, words", [
    ("CANCELLED by 1029", "2026-12-25T10:00:00", "cancelled_by_you", "after running 10 min"),
    ("CANCELLED by 1029", "Unknown", "cancelled_by_you", "before it started"),
    ("CANCELLED by 0", "2026-12-25T10:00:00", "cancelled_by_admin", "by root"),
    ("CANCELLED by 1500", "None", "cancelled_by_other", "user ID 1500"),
])
def test_cancelled(state, start, cause, words):
    r = diagnose(row(state=state, exit_code="0:0", start=start))
    assert r["cause"] == cause and words in r["explanation"]


@pytest.mark.parametrize("line, cause", [
    ("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB", "gpu_out_of_memory"),
    ("RuntimeError: No CUDA GPUs are available", "gpu_not_visible"),
    ("ERROR: Unable to locate a modulefile for 'gromacs/9'", "module_not_found"),
    ("/tmp/slurmd/job7306677/slurm_script: line 7: module: command not found",
     "module_command_missing"),
    ("./a.out: error while loading shared libraries: libmpi.so.40: cannot open shared object file",
     "shared_library"),
    ("ModuleNotFoundError: No module named 'torch'", "python_package"),
    ("/var/spool/slurmd/job7300001/slurm_script: line 9: gmx: command not found",
     "command_not_found"),
    ("write error: Disk quota exceeded", "disk_quota"),
    ("/var/spool/slurm/job/slurm_script: line 5: 123 Illegal instruction ./a.out",
     "illegal_instruction"),
    ("line 5: 4242 Segmentation fault (core dumped) ./a.out", "segfault"),
    ("MPI_ABORT was invoked on rank 3 in communicator MPI_COMM_WORLD", "mpi_error"),
    ("cp: cannot stat 'input.dat': No such file or directory", "missing_file"),
    ("bash: ./run: Permission denied", "permission_denied"),
])
def test_signs_in_the_output(line, cause):
    r = diagnose(logs={"/x/job.err": f"starting\n{line}\nmore\n"})
    assert r["cause"] == cause, r
    assert r["evidence"][0]["line"] == line and r["fix"]


def test_the_strongest_sign_wins_and_the_others_are_listed():
    log = ("cp: cannot stat 'x': No such file or directory\n"
           "ModuleNotFoundError: No module named 'numpy'\n")
    r = diagnose(logs={"/x/e": log})
    assert r["cause"] == "python_package"
    assert [s["kind"] for s in r["other_signs"]] == ["missing_file"]


def test_python_error_names_the_exception():
    log = ("Traceback (most recent call last):\n  File \"train.py\", line 3, in <module>\n"
           "    x = int('a')\nValueError: invalid literal for int() with base 10: 'a'\n")
    r = diagnose(logs={"/x/e": log})
    assert r["cause"] == "python_error"
    assert r["explanation"].endswith("ValueError: invalid literal for int() with base 10: 'a'.")


@pytest.mark.parametrize("code, cause", [("127:0", "command_not_found"), ("0:11", "segfault"),
                                         ("139:0", "segfault"), ("0:9", "killed"),
                                         ("126:0", "permission_denied"),
                                         ("0:4", "illegal_instruction"), ("3:0", "program_error")])
def test_exit_codes_without_logs(code, cause):
    r = diagnose(row(exit_code=code))
    assert r["cause"] == cause, r


def test_gpu_hints_depend_on_the_partition():
    log = {"/x/e": "RuntimeError: Found no NVIDIA driver on your system."}
    assert "has no GPUs" in diagnose(row(partition="orfoz"), logs=log)["fix"][0]
    assert "--nv" in diagnose(row(partition="akya-cuda"), logs=log)["fix"][0]
    oom = {"/x/e": "torch.OutOfMemoryError: CUDA out of memory."}
    assert "H200" in diagnose(row(partition="kolyoz-cuda"), logs=oom)["fix"][0]
    assert "H200" not in diagnose(row(partition="akya-cuda"), logs=oom)["fix"][0]


def test_completed_and_unfinished_jobs():
    assert diagnose(row(state="COMPLETED", exit_code="0:0"),
                    logs={"/x/o": "done\n"})["cause"] == "completed"
    assert diagnose(row(state="RUNNING", exit_code="0:0"))["cause"] == "not_finished"
    r = diagnose(row(state="COMPLETED", exit_code="0:0"),
                 logs={"/x/o": "Traceback (most recent call last):\nKeyError: 'x'\n"})
    assert r["cause"] == "python_error" and r["explanation"].startswith("Slurm says")


def test_the_job_facts():
    r = diagnose(row(state="TIMEOUT", elapsed_s="3700", timelimit_min="60", nodes="2",
                     alloc_cpus="224", alloc_tres="cpu=224,mem=486080M,node=2"))
    j = r["job"]
    assert (j["elapsed"], j["time_limit"], j["cores"], j["memory_reserved_per_node_gb"]) == (
        "1 h 01 min", "1 hour", 224, 237.3)
    assert diagnose(row(start="Unknown", state="CANCELLED by 1029"))["job"]["elapsed"] == \
        "never started"


@pytest.mark.parametrize("seconds, text", [(45, "45 s"), (600, "10 min"), (3600, "1 hour"),
                                           (3900, "1 h 05 min"), (4 * 3600, "4 hours"),
                                           (86400, "1 day"), (3 * 86400, "3 days"),
                                           (90000, "25 hours"), (86400 + 60, "24 h 01 min")])
def test_spans(seconds, text):
    assert failures._span(seconds) == text


def test_one_core():
    r = diagnose(row(state="OUT_OF_MEMORY", partition="debug", alloc_cpus="1",
                     alloc_tres="cpu=1,mem=2170M,node=1"))
    assert "1 core per node gives 2.1 GB" in r["fix"][0]


def test_module_messages_as_truba_prints_them():
    # Seen on TRUBA on 2026-12-25 (Environment Modules; jobs 7306677 and 7306703).
    r = diagnose(logs={"/x/o": "ERROR: Unable to locate a modulefile for 'no-such-program/9.9'\n"
                               "line 10: no-such-program: command not found\n"})
    assert r["cause"] == "module_not_found"
    assert "no module named no-such-program/9.9" in r["explanation"]
    assert [s["kind"] for s in r["other_signs"]] == ["command_not_found"]
    r = diagnose(logs={"/x/o": "line 7: module: command not found\n"
                               "line 8: no-such-program: command not found\n"})
    assert r["cause"] == "module_command_missing" and "#!/bin/bash -l" in r["fix"][0]
