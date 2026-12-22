from truba_mcp import rules


def script(*directives: str, body: str = "srun ./a.out") -> str:
    return "#!/bin/bash\n" + "".join(f"#SBATCH {d}\n" for d in directives) + body + "\n"


def test_parse_long_short_and_spaced_forms():
    s = script("--partition=hamsi", "-N 2", "-n112", "--time 1-00:00:00",
               "--job-name=x # comment")
    opts = rules.parse_directives(s)
    assert opts == {"partition": "hamsi", "nodes": "2", "ntasks": "112",
                    "time": "1-00:00:00", "job-name": "x"}


def test_directives_stop_at_first_command():
    s = "#!/bin/bash\n#SBATCH -p hamsi\necho hi\n#SBATCH -p orfoz\n"
    assert rules.parse_directives(s)["partition"] == "hamsi"


def test_walltime():
    assert rules.walltime_seconds("30") == 1800
    assert rules.walltime_seconds("10:00") == 600
    assert rules.walltime_seconds("02:00:00") == 7200
    assert rules.walltime_seconds("1-12") == 36 * 3600
    assert rules.walltime_seconds("3-00:00:00") == 3 * 86400
    assert rules.walltime_seconds("UNLIMITED") is None


def test_good_hamsi_job_has_no_problems():
    r = rules.check_script(script("-p hamsi", "-N 1", "--ntasks-per-node=56",
                                  "--time=01:00:00"))
    assert r["problems"] == [] and r["cpus_per_node"] == 56


def test_hamsi_wrong_core_count():
    r = rules.check_script(script("-p hamsi", "-n 4", "--time=01:00:00"))
    assert any("hamsi accepts only 56" in p for p in r["problems"])


def test_options_override_script():
    r = rules.check_script(script("-p hamsi", "-n 4", "--time=01:00:00"),
                           {"partition": "orfoz", "ntasks": "112", "nodes": "1"})
    assert r["problems"] == []


def test_gpu_cores_per_gpu_and_gpus_per_node():
    r = rules.check_script(script("-p akya-cuda", "--gres=gpu:2", "--ntasks-per-node=10",
                                  "--time=01:00:00"))
    assert any("exactly 20 cores" in p for p in r["problems"])
    r = rules.check_script(script("-p barbun-cuda", "--gres=gpu:4", "--ntasks-per-node=80",
                                  "--time=01:00:00"))
    assert any("can never fit" in p for p in r["problems"])
    r = rules.check_script(script("-p akya-cuda", "--ntasks-per-node=10", "--time=01:00:00"))
    assert any("no GPU" in p for p in r["problems"])


def test_walltime_limits():
    r = rules.check_script(script("-p debug", "-n 1", "-t 05:00:00"))
    assert any("at most 4 hours" in p for p in r["problems"])
    r = rules.check_script(script("-p hamsi", "--ntasks-per-node=56", "-t 4-00:00:00"))
    assert any("over 3 days" in p for p in r["problems"])


def test_memory_over_node():
    r = rules.check_script(script("-p hamsi", "--ntasks-per-node=56", "-t 1:00:00",
                                  "--mem=500G"))
    assert any("smp" in p for p in r["problems"])


def test_arf_acc_and_missing_shebang():
    r = rules.check_script("#SBATCH -p kolyoz-cuda\n./run\n")
    assert r["cluster"] == "arf-acc"
    assert any("needs --nodes" in p for p in r["problems"])
    assert any("no GPU is requested" in p for p in r["problems"])
    assert any("interpreter line" in p for p in r["problems"])
    r = rules.check_script(script("-p hamsi,kolyoz-cuda", "-N 1", "-n 56", "-t 1:00:00"))
    assert any("two separate clusters" in p for p in r["problems"])


def test_explain_reason():
    assert "cores" in rules.explain_reason("AssocGrpCpuLimit")
    assert rules.explain_reason("ReqNodeNotAvail, UnavailableNodes:hamsi3")
    assert rules.explain_reason("SomethingNew") is None
    assert "scancel 7272367 " in rules.explain_reason("JobHeldUser", "7272367")


def test_exact_node_count_required_on_node_partitions():
    for part in ("hamsi", "orfoz", "barbun"):
        r = rules.check_script(script(f"-p {part}", "--ntasks-per-node=56", "-t 1:00:00"))
        assert any("exact node count" in p for p in r["problems"]), part
    r = rules.check_script(script("-p hamsi", "-N 1-2", "--ntasks-per-node=56", "-t 1:00:00"))
    assert any("is a range" in p for p in r["problems"])
    r = rules.check_script(script("-p akya-cuda", "-N 1", "--gres=gpu:1", "-n 10", "-t 1:00:00"))
    assert r["problems"] == []
    for ok in (script("-p debug", "-n 1", "-t 30"), script("-p smp", "-n 1", "-t 1:00:00")):
        assert rules.check_script(ok)["problems"] == []


def test_no_partition_means_orfoz():
    r = rules.check_script(script("--ntasks-per-node=112", "-t 1:00:00"))
    assert any("orfoz" in w for w in r["warnings"])
    assert any("exact node count" in p for p in r["problems"])
    r = rules.check_script(script("-N 1", "--ntasks-per-node=100", "-t 1:00:00"))
    assert any("orfoz accepts only 56 or 112" in p for p in r["problems"])


# GPU requests: each case below was checked against TRUBA's own verdict with
# sbatch --test-only on 2026-12-22 (True: accepted).
GPU_CASES = [
    (["-p akya-cuda", "-N 1", "--ntasks-per-node=40", "--gres=gpu:4"], True),
    (["-p akya-cuda", "-N 1", "--ntasks-per-node=1", "--cpus-per-task=10", "--gres=gpu:1"], True),
    (["-p akya-cuda", "-N 1", "--ntasks-per-node=2", "--cpus-per-task=5", "--gres=gpu:1"], True),
    (["-p akya-cuda", "-N 1", "-c 10", "--gres=gpu:1"], True),
    (["-p akya-cuda", "-N 2", "-n 20", "--gres=gpu:1"], True),
    (["-p akya-cuda", "-N 1", "--ntasks-per-node=20", "--gpus-per-node=2"], True),
    (["-p akya-cuda", "-N 1", "--ntasks-per-node=10", "--gres=gpu"], True),
    (["-p akya-cuda", "-N 1", "--ntasks-per-node=10", "--gres=gpu:1", "--exclusive"], True),
    (["-p akya-cuda", "-N 1", "--ntasks-per-node=10", "--gres=gpu:1", "--cpus-per-gpu=10"], True),
    (["-p barbun-cuda", "-N 1", "-c 20", "--gres=gpu:1"], True),
    (["-p debug", "-n 1", "--gres=gpu:1"], True),
    (["-p debug", "-N 1", "--ntasks-per-node=5", "--gres=gpu:1"], True),
    (["-p debug", "-N 1", "--ntasks-per-node=40", "--gres=gpu:4"], True),
    (["-p akya-cuda", "-N 1", "--ntasks-per-node=5", "--gres=gpu:1"], False),
    (["-p akya-cuda", "-N 1", "-n 1", "--gres=gpu:1"], False),
    (["-p akya-cuda", "-N 1", "--ntasks-per-node=40", "--gres=gpu:1"], False),
    (["-p akya-cuda", "-N 1", "--ntasks-per-node=10", "--gres=gpu:2"], False),
    (["-p akya-cuda", "-N 1", "--gres=gpu:1"], False),                  # 1 core by default
    (["-p akya-cuda", "-N 1", "--exclusive", "--gres=gpu:1"], False),
    (["-p akya-cuda", "-N 1", "--cpus-per-gpu=10", "--gres=gpu:1"], False),
    (["-p akya-cuda", "-N 1", "--ntasks-per-node=10", "--gpus=1"], False),
    (["-p akya-cuda", "-N 1", "--ntasks-per-node=10", "--gpus-per-task=1"], False),
    (["-p akya-cuda", "-N 1", "--ntasks-per-node=10", "--gres=gpu:v100:1"], False),
    (["-p barbun-cuda", "-N 1", "--ntasks-per-node=20", "--gres=gpu:2"], False),
    (["-p barbun-cuda", "-N 1", "--ntasks-per-node=60", "--gres=gpu:3"], False),
    (["-p barbun-cuda", "-N 1", "--ntasks-per-node=20", "--gpus=1"], False),
    (["-p debug", "-n 1", "--gres=gpu:5"], False),
    (["-p hamsi", "-N 1", "--ntasks-per-node=56", "--gres=gpu:1"], False),
    (["-p orfoz", "-N 1", "--ntasks-per-node=56", "--gres=gpu:1"], False),
    (["-p smp", "-n 1", "--gres=gpu:1"], False),
    (["-N 1", "--ntasks-per-node=112", "--gres=gpu:1"], False),         # default orfoz
    (["-p hamsi", "-N 1"], False),                                      # 1 core by default
    (["-p hamsi", "-N 1", "--exclusive"], False),
]


def test_gpu_requests_agree_with_truba():
    for directives, accepted in GPU_CASES:
        r = rules.check_script(script(*directives, "-t 00:10:00"))
        assert (r["problems"] == []) is accepted, (directives, r["problems"])


def test_gpu_messages_name_the_fix():
    def problems(*d):
        return " ".join(rules.check_script(script(*d, "-t 1:00:00"))["problems"])
    assert "--gres=gpu:1" in problems("-p akya-cuda", "-N 1", "--ntasks-per-node=10",
                                      "--gres=gpu:v100:1")
    assert "refuses --gpus " in problems("-p akya-cuda", "-N 1", "--ntasks-per-node=10",
                                         "--gpus=1")
    assert "hamsi has no GPUs" in problems("-p hamsi", "-N 1", "--ntasks-per-node=56",
                                           "--gpus=1")
    r = rules.check_script(script("-p akya-cuda", "-N 1", "--cpus-per-gpu=10", "--gres=gpu:1"))
    assert r["cpus_per_node"] == 1 and any("--cpus-per-gpu" in n for n in r["notes"])


# Memory above MaxMemPerCPU: the cores Slurm gave held jobs on 2026-12-22
# (NumTasks x CPUs/Task in scontrol show job).
MEMORY_CASES = [
    (["-p akya-cuda", "-N 1", "--ntasks-per-node=10", "--gres=gpu:1", "--mem=200G"], 30),
    (["-p akya-cuda", "-N 1", "--ntasks-per-node=10", "--gres=gpu:1", "--mem-per-cpu=12000"], 20),
    (["-p orfoz", "-N 1", "--ntasks-per-node=56", "--mem=200G"], 112),
    (["-p barbun-cuda", "-N 1", "--ntasks-per-node=20", "--gres=gpu:1", "--mem=300G"], 40),
    (["-p orfoz", "-N 1", "--ntasks-per-node=112", "--mem=250G"], 224),
    (["-p hamsi", "-N 1", "--ntasks-per-node=56", "--mem=185G"], None),
    (["-p akya-cuda", "-N 1", "--ntasks-per-node=10", "--gres=gpu:1", "--mem=90G"], None),
    (["-p orfoz", "-N 1", "--ntasks-per-node=56", "--mem=0"], None),
]


def test_memory_per_core_raises_the_cores():
    for directives, cores in MEMORY_CASES:
        r = rules.check_script(script(*directives, "-t 1:00:00"))
        assert r["cpus_per_node_after_memory"] == cores, directives
    r = rules.check_script(script(*MEMORY_CASES[0][0], "-t 1:00:00"))
    assert r["problems"] == [] and "30 cores per node instead of 10" in r["warnings"][0]
    assert "at most 92 GB" in r["warnings"][0]
    r = rules.check_script(script(*MEMORY_CASES[4][0], "-t 1:00:00"))
    assert any("can never start" in p for p in r["problems"])


# kolyoz-cuda on ARF-ACC, with sbatch --test-only from a regular account on
# 2026-12-22: TRUBA's verdict for each (the live tests ask again).
ACC_CASES = [
    (["-p kolyoz-cuda", "-N 1", "-n 16", "--gres=gpu:1"], True),
    (["-p kolyoz-cuda", "-N 1", "-n 8", "--gres=gpu:1"], False),
    (["-p kolyoz-cuda", "-N 1", "-n 1", "--gres=gpu:1"], False),
    (["-p kolyoz-cuda", "-N 1", "-n 32", "--gres=gpu:1"], False),
    (["-p kolyoz-cuda", "-N 1", "-n 32", "--gres=gpu:2"], True),
    (["-p kolyoz-cuda", "-N 1", "-n 48", "--gres=gpu:3"], True),
    (["-p kolyoz-cuda", "-N 1", "-n 64", "--gres=gpu:4"], True),
    (["-p kolyoz-cuda", "-N 1", "-n 1", "-c 16", "--gres=gpu:1"], True),
    (["-p kolyoz-cuda", "-N 1", "-n 4", "-c 4", "--gres=gpu:1"], True),
    (["-p kolyoz-cuda", "-n 16", "--gres=gpu:1"], False),
    (["-p kolyoz-cuda", "-N 1", "-n 16", "--gpus=1"], False),
    (["-p kolyoz-cuda", "-N 1", "-n 16", "--gpus-per-node=1"], True),
    (["-p kolyoz-cuda", "-N 1", "-n 16", "--gres=gpu:h100:1"], False),
    (["-p kolyoz-cuda", "-N 1", "--cpus-per-gpu=16", "--gres=gpu:1"], False),
    (["-p kolyoz-cuda", "-N 1", "-n 16"], False),
    (["-p kolyoz-cuda", "-N 1", "-n 16", "--gres=gpu:1", "-C H100"], True),
    (["-p kolyoz-cuda", "-N 1", "-n 16", "--gres=gpu:1", "-C H200"], True),
    (["-p kolyoz-cuda", "-N 2", "--ntasks-per-node=64", "--gres=gpu:4"], True),
    (["-p kolyoz-cuda", "-N 2", "--ntasks-per-node=16", "--gres=gpu:1"], True),
    (["-p kolyoz-cuda", "-N 2", "-n 32", "--gres=gpu:1"], True),
    (["-p kolyoz-cuda", "-N 1-2", "-n 16", "--gres=gpu:1"], True),
    (["-p kolyoz-cuda", "-N 1", "-n 80", "--gres=gpu:5"], False),
    (["-p kolyoz-cuda", "-N 1", "--exclusive", "--gres=gpu:4"], False),
]
# CPUs per node after memory on kolyoz-cuda (held jobs, 2026-12-22).
ACC_MEMORY_CASES = [
    (["-p kolyoz-cuda", "-N 1", "-n 16", "--gres=gpu:1", "--mem-per-cpu=20000"], 32),
    (["-p kolyoz-cuda", "-N 1", "-n 16", "--gres=gpu:1", "--mem=300G"], None),
]


def test_kolyoz_rules_agree_with_truba():
    for directives, accepted in ACC_CASES:
        r = rules.check_script(script(*directives, "-t 00:10:00"))
        assert (r["problems"] == []) is accepted, (directives, r["problems"])
        assert r["cluster"] == "arf-acc"
    for directives, cores in ACC_MEMORY_CASES:
        r = rules.check_script(script(*directives, "-t 00:10:00"))
        assert r["cpus_per_node_after_memory"] == cores, directives
    r = rules.check_script(script(*ACC_MEMORY_CASES[1][0], "-t 00:10:00"))
    assert any("kept as asked at submit" in n for n in r["notes"])


def test_kolyoz_details():
    def check(*d, cluster="arf"):
        return rules.check_script(script(*d), cluster=cluster)
    r = check("-N 1", "-n 16", "--gres=gpu:1", "-t 1:00:00", cluster="arf-acc")
    assert r["problems"] == [] and r["warnings"] == [] and r["cluster"] == "arf-acc"
    assert any("goes to kolyoz-cuda" in n for n in r["notes"])
    r = check("-p kolyoz-cuda", "-N 1", "-n 16", "--gres=gpu:1")
    assert any("only 2 minutes" in w for w in r["warnings"])
    r = check("-p kolyoz-cuda", "-N 1", "-n 16", "--gres=gpu:h100:1", "-t 1:00:00")
    assert "-C H100 or -C H200" in r["problems"][0]
    r = check("-p kolyoz-cuda", "-N 1", "-n 16", "--gres=gpu:1", "-C A100", "-t 1:00:00")
    assert any("matches no node" in w for w in r["warnings"])
    r = check("-p kolyoz-cuda", "-N 1", "-n 16", "--gres=gpu:1", "-t 1:00:00",
              "-D /arf/home/x")
    assert r["problems"] == []
    r = check("-p kolyoz-cuda", "-N 1", "-n 16", "--gres=gpu:1", "-t 1:00:00", "--mem=2T")
    assert any("more than a kolyoz-cuda node" in p and "smp" not in p for p in r["problems"])
    assert rules.cluster_of("kolyoz-cuda") == "arf-acc" and rules.cluster_of("hamsi") == "arf"
