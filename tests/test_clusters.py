"""ARF and ARF-ACC together, offline: each cluster has its own stub Slurm
commands, so every answer shows which cluster it came from."""

import json
import stat

import pytest

from test_server import STUBS, LocalRemote, call
from test_submit import EXTRA_STUBS, SBATCH, SQUEUE
from truba_mcp import server, submit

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
    r = call("submit_job", {"script": KOLYOZ}).structured_content
    assert r["submitted"] and r["cluster"] == "arf-acc" and r["job_id"] == "1724601"
    assert (both / "acc.log.submit").exists() and not (both / "arf.log.submit").exists()
    assert submit.read_log()[-1]["cluster"] == "arf-acc"
    r = call("cancel_job", {"job_id": "1724601", "cluster": "arf"})
    assert r.is_error and "submitted to ARF-ACC" in r.content[0].text
    r = call("cancel_job", {"job_id": "1724601"}).structured_content
    assert r["cancelled"] and r["cluster"] == "arf-acc"
    assert (both / "acc.log.scancel").read_text().split() == ["1724601"]


def test_cancel_own_job_needs_the_cluster(both):
    (both / "config.toml").write_text('[submit]\ncancel = "own"\n')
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
