"""ARF and ARF-ACC together, offline: each cluster has its own stub Slurm
commands, so every answer shows which cluster it came from."""

import json
import stat
from pathlib import Path

import pytest

from test_server import STUBS, LocalRemote, call
from test_submit import EXTRA_STUBS, SBATCH, SQUEUE
from truba_mcp import rules, server, submit

ACC_STUBS = {
    "id": "#!/bin/sh\necho tester\n",
    "scancel": '#!/bin/sh\necho "$*" >> "$STUB_LOG.scancel"\n',
    "sacctmgr": "#!/bin/sh\necho tester\n",
    "squeue": r"""#!/bin/sh
case "$*" in
  *"%u|%T"*) case "$*" in *1724601*|*1724500*) echo "tester|PENDING|kolyoz-cuda|acc job" ;; esac; exit 0 ;;
  *"-o %T"*) exit 0 ;;
  *"-o %i"*) echo 1724500; exit 0 ;;
  *"-t PD -o %i"*) exit 0 ;;
  *"-j "*) exit 0 ;;
esac
printf '1724500\tRUNNING\tkolyoz-cuda\ttester\tnormal\t16\t1\tgres:gpu:1\t1:00\t1-00:00:00\t2026-12-22T09:00:00\t2026-12-22T08:59:00\tNone\tkolyoz9\t/arf/scratch/tester/gpu\tacc job\n'
""",
    "scontrol": r"""#!/bin/sh
case "$1 $2" in
  "show partition") echo "PartitionName=kolyoz-cuda AllowGroups=ALL Default=NO DefaultTime=00:02:00 MaxNodes=UNLIMITED MaxTime=3-00:00:00 DefMemPerCPU=14000 MaxMemPerCPU=16000 QoS=N/A State=UP" ;;
  "show config") echo "ClusterName             = cuda" ;;
  "show job") for id; do :; done
              [ "$id" = 1724500 ] || [ "$id" = 999 ] || { echo "slurm_load_jobs error: Invalid job id specified" >&2; exit 1; }
              echo "JobId=$id JobName=acc UserId=tester(1) JobState=RUNNING Partition=kolyoz-cuda TRES=cpu=16,mem=224000M,node=1,gres/gpu=1" ;;
esac
""",
    "sinfo": r"""#!/bin/sh
[ "$1" = -V ] && { echo "slurm 23.02.5"; exit 0; }
printf 'kolyoz-cuda\tup\t3-00:00:00\t59\t3000/0/776/3776\n'
""",
    "sacct": r"""#!/bin/sh
printf '1724400\tCOMPLETED\tkolyoz-cuda\ttester\t16\t16\t2026-12-21T10:00:00\t2026-12-21T10:01:00\t2026-12-21T11:00:00\t00:59:00\t01:00:00\t0:0\tkolyoz9\tbilling=16,cpu=16,gres/gpu=1,mem=224000M,node=1\ttrain\n'
""",
    "sbatch": r"""#!/bin/sh
body=$(cat)
case "$*" in
  *--parsable*) echo "$* | $(pwd)" >> "$STUB_LOG.submit"; echo 1724601; exit 0 ;;
esac
echo "$*" > "$STUB_LOG"
echo "sbatch: Job 1724600 to start at 2030-01-01T10:00:00 using 16 processors on nodes kolyoz9 in partition kolyoz-cuda" >&2
""",
    "module": "#!/bin/sh\nprintf '/arf/sw/modulefiles:\\nnvhpc/24.5\\ngromacs/2024-cuda\\n' >&2\n",
    "seff": "#!/bin/sh\n[ \"$1\" = 1724400 ] || { echo 'Job not found.' >&2; exit 1; }\necho \"Job ID: $1\"\n",
}

KOLYOZ = """#!/bin/bash
#SBATCH -p kolyoz-cuda
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --gres=gpu:1
#SBATCH -t 00:10:00
python train.py
"""


def stubs(folder, bodies):
    folder.mkdir()
    for name, body in bodies.items():
        f = folder / name
        f.write_text(body)
        f.chmod(f.stat().st_mode | stat.S_IEXEC)


@pytest.fixture
def both(tmp_path, monkeypatch):
    arf_stubs = {**STUBS, **EXTRA_STUBS, "sbatch": SBATCH, "squeue": SQUEUE,
                 "seff": "#!/bin/sh\n[ \"$1\" = 801 ] || { echo 'Job not found.' >&2; exit 1; }\n"
                         "echo \"Job ID: $1\"\n"}
    stubs(tmp_path / "arf", arf_stubs)
    stubs(tmp_path / "acc", ACC_STUBS)
    arf = LocalRemote(tmp_path / "arf", tmp_path / "arf.log")
    acc = LocalRemote(tmp_path / "acc", tmp_path / "acc.log")
    arf.host, acc.host = "local-arf", "local-acc"
    monkeypatch.setattr(server, "remote", arf)
    monkeypatch.setattr(server, "acc_remote", acc)
    fake = tmp_path / "fs"
    (fake / "arf/scratch/tester").mkdir(parents=True)
    monkeypatch.setattr(server, "SUBMIT", server.SUBMIT
                        .replace("root=/arf/scratch/", f"root={fake}/arf/scratch/")
                        .replace("wd=$1;", f"wd={fake}$1;"))
    monkeypatch.setenv("TRUBA_MCP_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(server, "_session_submits", 0)
    server.enable_submit_tools()
    yield tmp_path
    server.disable_submit_tools()


def test_connection_to_both(both):
    r = call("check_connection").structured_content
    assert [c["cluster"] for c in r["clusters"]] == ["arf", "arf-acc"]
    assert r["clusters"][1]["slurm_cluster"] == "cuda"
    assert r["clusters"][1]["ssh_destination"] == "local-acc" and "note" not in r


def test_queue_history_and_partitions_name_the_cluster(both):
    jobs = call("my_jobs").structured_content["jobs"]
    assert {(j["cluster"], j["job_id"]) for j in jobs} == {
        ("arf", "700"), ("arf", "777"), ("arf-acc", "1724500")}
    acc_only = call("my_jobs", {"cluster": "arf-acc"}).structured_content
    assert [j["job_id"] for j in acc_only["jobs"]] == ["1724500"]
    hist = call("job_history", {"days": 7}).structured_content["jobs"]
    gpu = [j for j in hist if j["cluster"] == "arf-acc"][0]
    assert gpu["gpus"] == "1" and [j["gpus"] for j in hist if j["cluster"] == "arf"] == ["", ""]
    parts = call("partitions").structured_content["partitions"]
    k = [p for p in parts if p["partition"] == "kolyoz-cuda"][0]
    assert k["cluster"] == "arf-acc" and k["default_time"] == "00:02:00"
    assert k["max_mem_per_cpu_mb"] == "16000"


def test_one_cluster_down_still_answers_for_the_other(both):
    (both / "acc" / "squeue").write_text("#!/bin/sh\necho 'squeue: error: down' >&2\nexit 1\n")
    r = call("my_jobs").structured_content
    assert {j["cluster"] for j in r["jobs"]} == {"arf"}
    assert "down" in r["errors"]["arf-acc"]


def test_job_tools_find_the_cluster(both):
    # The ARF stub knows every job but 999; the ARF-ACC stub knows 999.
    r = call("job_details", {"job_id": "999"}).structured_content
    assert r["cluster"] == "arf-acc" and r["jobs"][0]["Partition"] == "kolyoz-cuda"
    assert call("job_details", {"job_id": "777"}).structured_content["cluster"] == "arf"
    r = call("job_details", {"job_id": "123"}).structured_content
    assert r["cluster"] == "arf"
    r = call("job_details", {"job_id": "999", "cluster": "arf"})
    assert r.is_error and "on ARF " in r.content[0].text
    text = call("job_efficiency", {"job_id": "1724400"}).content[0].text
    assert text.startswith("Cluster: ARF-ACC")


def test_kolyoz_scripts_are_checked_on_arf_acc(both):
    r = call("check_job_script", {"script": KOLYOZ}).structured_content
    assert r["cluster"] == "arf-acc" and r["accepted"] and r["problems"] == []
    assert r["estimate"]["partition"] == "kolyoz-cuda"
    assert (both / "acc.log").exists() and not (both / "arf.log").exists()
    no_partition = KOLYOZ.replace("#SBATCH -p kolyoz-cuda\n", "")
    r = call("check_job_script", {"script": no_partition, "cluster": "arf-acc"}).structured_content
    assert r["cluster"] == "arf-acc" and r["warnings"] == []
    r = call("check_job_script", {"script": KOLYOZ, "cluster": "arf"}).structured_content
    assert r["cluster"] == "arf-acc" and any("Checked on ARF-ACC" in n for n in r["notes"])


def test_modules_by_cluster(both):
    r = call("find_module", {"name": "gromacs"}).structured_content
    assert r["by_cluster"]["arf-acc"] == ["gromacs/2024-cuda"]
    assert "gromacs/2024-cuda" in r["modules"] and "gromacs/2023.3" in r["modules"]


def test_quota_has_a_part_per_cluster(both, monkeypatch):
    fake = both / "myquota"
    fake.write_text('echo "Slurm account: $(sacctmgr)"\n')
    monkeypatch.setattr(server, "_myquota_path", lambda: fake)
    text = call("quota").content[0].text
    assert text == "== ARF ==\nSlurm account: acct1\n\n== ARF-ACC ==\nSlurm account: tester"
    assert call("quota", {"cluster": "arf-acc"}).content[0].text == "Slurm account: tester"


def test_submit_and_cancel_on_arf_acc(both):
    (both / "config.toml").write_text('[submit]\npartitions = ["kolyoz-cuda"]\n'
                                      'max_cores = 16\nmax_gpus = 1\nmax_time = "01:00:00"\n')
    server.read_limits()  # as a new session would
    r = call("submit_job", {"script": KOLYOZ}).structured_content
    # A GPU job whose commands show no GPU use waits for the user's yes.
    assert not r["submitted"] and "resource_use" in r["reason"]
    assert r["check"]["resource_use"][0].startswith(rules.NO_GPU_SIGN)
    r = call("submit_job", {"script": KOLYOZ, "acknowledge_warnings": True}).structured_content
    assert r["submitted"] and r["cluster"] == "arf-acc" and r["job_id"] == "1724601"
    sent = Path(r["script_file"]).read_text()
    assert "gpu-usage-$SLURM_JOB_ID.csv" in sent and sent.index("#SBATCH -t") < sent.index(
        "nvidia-smi") < sent.index("python train.py")
    assert r["gpu_use_log"].startswith(f"{r['workdir']}/gpu-usage-1724601.csv")
    assert (both / "acc.log.submit").exists() and not (both / "arf.log.submit").exists()
    assert submit.read_log()[-1]["cluster"] == "arf-acc"
    r = call("cancel_job", {"job_id": "1724601", "cluster": "arf"})
    assert r.is_error and "submitted to ARF-ACC" in r.content[0].text
    r = call("cancel_job", {"job_id": "1724601"}).structured_content
    assert r["cancelled"] and r["cluster"] == "arf-acc"
    assert (both / "acc.log.scancel").read_text().split() == ["1724601"]


def test_cancel_own_job_needs_the_cluster(both):
    (both / "config.toml").write_text('[submit]\ncancel = "own"\n')
    server.read_limits()
    r = call("cancel_job", {"job_id": "1724500"})
    assert r.is_error and "say which cluster" in r.content[0].text
    assert not (both / "acc.log.scancel").exists()
    r = call("cancel_job", {"job_id": "1724500", "cluster": "arf-acc"}).structured_content
    assert r["cancelled"] and r["cluster"] == "arf-acc"


def test_arf_acc_not_set_up(both, monkeypatch):
    monkeypatch.setattr(server, "acc_remote", None)
    r = call("check_job_script", {"script": KOLYOZ})
    assert r.is_error and "TRUBA_ACC_HOST" in r.content[0].text
    assert call("my_jobs", {"cluster": "arf-acc"}).is_error
    assert {j["cluster"] for j in call("my_jobs").structured_content["jobs"]} == {"arf"}


def test_wait_times_and_efficiency_keep_clusters_apart(both):
    rows = [
        {"cluster": "arf", "job_id": "5", "name": "a", "partition": "hamsi", "state": "COMPLETED",
         "alloc_cpus": "56", "elapsed_s": "3600", "total_cpu": "56:00:00", "timelimit_min": "60",
         "alloc_tres": "cpu=56,mem=100G,node=1", "max_rss": "", "nodes": "1",
         "start": "2026-12-20T10:00:00"},
        {"cluster": "arf-acc", "job_id": "5", "name": "b", "partition": "kolyoz-cuda",
         "state": "COMPLETED", "alloc_cpus": "16", "elapsed_s": "3600", "total_cpu": "1:00:00",
         "timelimit_min": "60", "alloc_tres": "cpu=16,gres/gpu=1,mem=224000M,node=1",
         "max_rss": "", "nodes": "1", "start": "2026-12-20T10:00:00"},
    ]
    from truba_mcp import analysis
    jobs = analysis.efficiency(rows)["jobs"]
    assert sorted((j["cluster"], j["job_id"]) for j in jobs) == [("arf", "5"), ("arf-acc", "5")]
    assert [j.get("gpus") for j in jobs if j["cluster"] == "arf-acc"] == [1]
    assert json.dumps(jobs)


def test_check_looks_into_the_programs_a_gpu_script_runs(both):
    work = both / "fs/arf/scratch/tester/gpu"
    work.mkdir(parents=True)
    script = KOLYOZ.replace("#SBATCH -t 00:10:00\n", f"#SBATCH -t 00:10:00\n#SBATCH --chdir={work}\n")
    r = call("check_job_script", {"script": script}).structured_content
    assert r["resource_use"] and r["resource_use"][0].startswith(rules.NO_GPU_SIGN)
    (work / "train.py").write_text("import numpy as np\nimport torch\nx = torch.ones(3).cuda()\n")
    r = call("check_job_script", {"script": script}).structured_content
    assert r["resource_use"] == []
    assert any("train.py" in n and "torch" in n for n in r["notes"])


USAGE_ACCT = (
    "1724700\t1724700\ttrain\tRUNNING\tkolyoz-cuda\t32\t1200\t00:00:00\t"
    "billing=32,cpu=32,gres/gpu=2,mem=448000M,node=1\t1\tkolyoz9\t/arf/scratch/tester/gpu\t"
    "2026-12-22T10:00:00\n"
    "1724700.batch\t1724700.batch\tbatch\tRUNNING\t\t32\t1200\t00:00:00\t\t1\tkolyoz9\t\t"
    "2026-12-22T10:00:00\n")


def test_job_usage_running_gpu_job(both):
    (both / "acc" / "sacct").write_text(sacct_stub(USAGE_ACCT))
    (both / "acc" / "squeue").write_text("#!/bin/sh\necho 'RUNNING|gres:gpu:2|1'\n")
    # Like Slurm 23.02's sstat: no --delimiter option, "|" with -P.
    (both / "acc" / "sstat").write_text(
        "#!/bin/sh\ncase \"$*\" in *--delimiter*) echo 'sstat: unrecognized option' >&2; "
        "exit 1 ;; esac\nprintf '1724700.batch|cpu=05:20:00,mem=1G\\n'\n")
    (both / "acc" / "srun").write_text(
        "#!/bin/sh\necho 'kolyoz9, 0, 97, 30210, 81559'\necho 'kolyoz9, 1, 0, 0, 81559'\n")
    for f in ("sstat", "srun"):
        (both / "acc" / f).chmod(0o755)
    monkey_arf_has_no_such_job(both)
    r = call("job_usage", {"job_id": "1724700"}).structured_content
    assert r["cluster"] == "arf-acc" and r["gpus"] == 2 and r["cpu_busy_percent"] == 50
    assert [g["busy_percent"] for g in r["gpu_now"]] == [97.0, 0.0]
    assert len(r["warnings"]) == 1 and r["warnings"][0].startswith("GPU 1 on kolyoz9: no program")
    assert any("cores come with each GPU" in n for n in r["notes"]) is False


def sacct_stub(rows: str) -> str:
    """sacct that answers -o WorkDir and -o JobIDRaw from the first row."""
    first = rows.split("\n")[0].split("\t")
    return (f"#!/bin/sh\ncase \"$*\" in *'-o WorkDir'*) echo '{first[11]}' ;;\n"
            f"  *'-o JobIDRaw'*) echo '{first[1]}' ;;\n  *) printf '{rows}' ;;\nesac\n")


def monkey_arf_has_no_such_job(both):
    (both / "arf" / "sacct").write_text("#!/bin/sh\nexit 0\n")


def test_job_usage_finished_jobs(both):
    log = both / "fs" / "gpu-usage-1724701.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(f"2026/12/22 10:{i:02d}:00.000, 0, {90 if i % 2 else 80}, 30000, 81559\n"
                           f"2026/12/22 10:{i:02d}:00.000, 1, 3, 20000, 81559\n"
                           for i in range(10)))
    acct = (f"1724701\t1724701\ttrain\tCOMPLETED\tkolyoz-cuda\t32\t3600\t01:00:00\t"
            f"cpu=32,gres/gpu=2,node=1\t1\tkolyoz9\t{log.parent}\t2026-12-22T10:00:00\n")
    (both / "acc" / "sacct").write_text(sacct_stub(acct))
    (both / "acc" / "squeue").write_text("#!/bin/sh\nexit 0\n")
    monkey_arf_has_no_such_job(both)
    r = call("job_usage", {"job_id": "1724701"}).structured_content
    gpus = r["gpu_log"]["gpus"]
    assert [(g["gpu"], g["looks"], g["average_busy_percent"]) for g in gpus] == [
        ("0", 10, 85), ("1", 10, 3)]
    assert r["warnings"] == [w for w in r["warnings"] if w.startswith("GPU 1 was busy 3%")] != []
    assert r["cpu_busy_percent"] == 3 and any("cores come with each GPU" in n for n in r["notes"])
    # A CPU job on ARF that left most cores idle.
    acct = ("801\t801\tsim\tCOMPLETED\thamsi\t56\t7200\t02:00:00\tcpu=56,node=1\t1\t"
            "hamsi5\t/arf/scratch/tester\t2026-12-22T08:00:00\n")
    (both / "arf" / "sacct").write_text(sacct_stub(acct))
    (both / "acc" / "sacct").write_text("#!/bin/sh\nexit 0\n")
    r = call("job_usage", {"job_id": "801"}).structured_content
    assert r["cluster"] == "arf" and "gpus" not in r and r["cpu_busy_percent"] == 2
    assert r["warnings"][0].startswith("Its 56 cores were busy 2% of the time: most sat idle")


def test_job_usage_takes_the_newer_of_two_jobs_with_one_id(both):
    old = ("1724702\t1724702\told\tCOMPLETED\thamsi\t56\t600\t09:00:00\tcpu=56,node=1\t1\t"
           "hamsi1\t/arf/scratch/tester\t2019-03-01T10:00:00\n")
    new = ("1724702\t1724702\tnew\tCOMPLETED\tkolyoz-cuda\t16\t600\t00:10:00\t"
           "cpu=16,gres/gpu=1,node=1\t1\tkolyoz9\t/arf/scratch/tester\t2026-12-22T10:00:00\n")
    (both / "arf" / "sacct").write_text(sacct_stub(old))
    (both / "acc" / "sacct").write_text(sacct_stub(new))
    (both / "acc" / "squeue").write_text("#!/bin/sh\nexit 0\n")
    r = call("job_usage", {"job_id": "1724702"}).structured_content
    assert r["cluster"] == "arf-acc" and r["name"] == "new"
    assert any("Both clusters have a job 1724702" in n for n in r["notes"])
    assert call("job_usage", {"job_id": "1724702", "cluster": "arf"}).structured_content[
        "name"] == "old"


def test_arf_gpu_jobs_are_known_from_their_cores(both):
    # ARF records no GPUs; on akya-cuda each GPU comes with exactly 10 cores.
    acct = ("7274990\t7274990\ttrain\tCOMPLETED\takya-cuda\t20\t3600\t00:20:00\t"
            "billing=20,cpu=20,mem=180000M,node=1\t1\takya9\t/arf/scratch/tester\t"
            "2026-12-22T09:00:00\n")
    (both / "arf" / "sacct").write_text(sacct_stub(acct))
    (both / "acc" / "sacct").write_text("#!/bin/sh\nexit 0\n")
    r = call("job_usage", {"job_id": "7274990"}).structured_content
    assert r["cluster"] == "arf" and r["gpus"] == 2 and "10 cores" in r["gpus_from"]
    assert any("not known" in n for n in r["notes"])
    assert any("cores come with each GPU" in n for n in r["notes"]) and r["warnings"] == []

    from truba_mcp import analysis
    row = {"cluster": "arf", "job_id": "7274990", "name": "train", "partition": "akya-cuda",
           "state": "COMPLETED", "alloc_cpus": "20", "elapsed_s": "3600",
           "total_cpu": "00:20:00", "timelimit_min": "120",
           "alloc_tres": "billing=20,cpu=20,mem=180000M,node=1", "max_rss": "", "nodes": "1",
           "start": "2026-12-22T09:00:00"}
    job = analysis.efficiency([row])["jobs"][0]
    assert job["gpus"] == 2 and "a GPU job" in job["advice"][0]
    assert not any("ask for fewer" in a for a in job["advice"])
    assert analysis.gpu_count("debug", 10, "cpu=10") == (None, False)
    assert analysis.gpu_count("kolyoz-cuda", 16, "cpu=16,gres/gpu=1") == (1, False)
