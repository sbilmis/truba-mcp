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
    assert any("ARF-ACC" in p for p in r["problems"])
    assert any("interpreter line" in p for p in r["problems"])


def test_explain_reason():
    assert "cores" in rules.explain_reason("AssocGrpCpuLimit")
    assert rules.explain_reason("ReqNodeNotAvail, UnavailableNodes:hamsi3")
    assert rules.explain_reason("SomethingNew") is None
    assert rules.explain_reason("JobHeldUser", "7272367").endswith("scontrol release 7272367")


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
