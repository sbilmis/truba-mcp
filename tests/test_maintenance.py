"""Reservations, offline: scontrol show reservation -o lines in Slurm 23.02's
format (TRUBA had none to copy on 2026-12-25), matched to partitions node by
node, and what they mean for a job that would start now."""

from datetime import datetime

import pytest

from truba_mcp import maintenance

MAINT = ("ReservationName=bakim StartTime=2027-01-02T08:00:00 EndTime=2027-01-03T18:00:00 "
         "Duration=1-10:00:00 Nodes=orfoz[169-172],hamsi1 NodeCnt=5 CoreCnt=504 Features=(null) "
         "PartitionName=(null) Flags=MAINT,IGNORE_JOBS,SPEC_NODES,ALL_NODES TRES=cpu=504 "
         "Users=root Groups=(null) Accounts=(null) Licenses=(null) State=INACTIVE "
         "BurstBuffer=(null) Watts=n/a MaxStartDelay=(null) Comment=Planned maintenance of "
         "the storage")
PROJECT = ("ReservationName=projx StartTime=2026-12-20T00:00:00 EndTime=2027-01-31T00:00:00 "
           "Duration=42-00:00:00 Nodes=barbun121 NodeCnt=1 CoreCnt=40 Features=(null) "
           "PartitionName=barbun-cuda Flags=SPEC_NODES TRES=cpu=40 Users=(null) Groups=(null) "
           "Accounts=projx Licenses=(null) State=ACTIVE BurstBuffer=(null) Watts=n/a "
           "MaxStartDelay=(null)")
MINE = ("ReservationName=course StartTime=2026-12-26T09:00:00 EndTime=2026-12-26T17:00:00 "
        "Duration=08:00:00 Nodes=hamsi1 NodeCnt=1 CoreCnt=56 Features=(null) "
        "PartitionName=(null) Flags=SPEC_NODES TRES=cpu=56 Users=tester,other Groups=(null) "
        "Accounts=(null) Licenses=(null) State=INACTIVE BurstBuffer=(null) Watts=n/a "
        "MaxStartDelay=(null)")
OVER = MINE.replace("course", "old").replace("2026-12-26T", "2026-12-01T")
NODEPART = "\n".join(f"{n} {p}" for p, ns in {
    "orfoz": ["orfoz169", "orfoz170", "orfoz171", "orfoz172"],
    "debug": ["orfoz169", "orfoz170", "hamsi1", "hamsi2"],
    "hamsi": ["hamsi1", "hamsi2"],
    "barbun-cuda": ["barbun121", "barbun122"]}.items() for n in ns)


def sections(*lines, now="2026-12-25T12:00:00", me="tester\nacct1\n"):
    sec = {"RESVNOW": now, "RESV": "\n".join(lines), "NODEPART": NODEPART, "RESVME": me}
    nodes = {"bakim": "orfoz169\norfoz170\norfoz171\norfoz172\nhamsi1",
             "projx": "barbun121", "course": "hamsi1", "old": "hamsi1"}
    for line in lines:
        name = line.split()[0].split("=")[1]
        sec[f"RESVNODES {name}"] = nodes[name]
    return sec


def snap(*lines, **kw):
    return maintenance.parse(sections(*lines, **kw))


def test_parse():
    s = snap(MAINT, PROJECT, MINE)
    assert s.now == datetime(2026, 12, 25, 12)
    m, p, c = s.reservations
    assert (m.name, m.maintenance, m.state, m.start, m.end) == (
        "bakim", True, "INACTIVE", datetime(2027, 1, 2, 8), datetime(2027, 1, 3, 18))
    assert m.comment == "Planned maintenance of the storage" and m.users == ["root"]
    assert m.nodes == {"orfoz169", "orfoz170", "orfoz171", "orfoz172", "hamsi1"}
    assert (m.for_you, p.for_you, c.for_you) == (False, False, True)
    assert p.accounts == ["projx"] and not p.maintenance and p.comment == ""
    assert s.partition_nodes["debug"] == {"orfoz169", "orfoz170", "hamsi1", "hamsi2"}
    assert snap(PROJECT, me="tester\nprojx\n").reservations[0].for_you


@pytest.mark.parametrize("names, mine, allowed", [
    ([], {"a"}, None), (["a", "b"], {"b"}, True), (["a"], {"c"}, False),
    (["-a"], {"c"}, True), (["-a", "-b"], {"a"}, False)])
def test_who_may_use_a_reservation(names, mine, allowed):
    assert maintenance._allowed(names, mine) is allowed


def test_nothing_reserved():
    s = maintenance.parse({"RESVNOW": "2026-12-25T12:00:00"})
    assert s.reservations == [] and maintenance.summary(s) == []
    assert maintenance.effects(s, "orfoz", 3600) == []


def test_summary_per_partition():
    out = maintenance.summary(snap(MAINT, PROJECT, MINE, OVER))
    assert [r["name"] for r in out] == ["bakim", "projx", "course"]   # "old" is over
    m, p, c = out
    assert m["partitions"] == {"debug": "3 of 4 nodes", "hamsi": "1 of 2 nodes",
                               "orfoz": "4 of 4 nodes"}
    assert (m["start"], m["end"], m["under_way"], m["maintenance"]) == (
        "2027-01-02 08:00", "2027-01-03 18:00", False, True)
    assert m["comment"] == "Planned maintenance of the storage"
    assert p["under_way"] and p["partitions"] == {"barbun-cuda": "1 of 2 nodes"}
    assert c["you_may_use_it"] and "--reservation=course" in c["note"]


def test_a_long_job_waits_for_a_maintenance_that_holds_the_whole_partition():
    s = snap(MAINT, now="2027-01-01T12:00:00")
    (e,) = maintenance.effects(s, "orfoz", 3 * 86400)
    assert (e["nodes_held"], e["partition_nodes"], e["maintenance"]) == (4, 4, True)
    assert "holds all 4 nodes of orfoz" in e["effect"]
    assert "(3 days) started now would still run at 2027-01-02 08:00" in e["effect"]
    assert "waiting until 2027-01-03 18:00" in e["effect"]
    assert "With a time limit under 20 hours it could start, and end, before" in e["effect"]
    # A job that ends before the maintenance is not affected, nor one on a week before.
    assert maintenance.effects(s, "orfoz", 12 * 3600) == []
    assert maintenance.effects(snap(MAINT), "orfoz", 3 * 86400) == []


def test_part_of_a_partition():
    (e,) = maintenance.effects(snap(MAINT), "debug", 8 * 86400)
    assert "holds 3 of the 4 nodes of debug" in e["effect"]
    assert "can use only the other 1" in e["effect"]
    assert maintenance.effects(snap(MAINT), "barbun-cuda", 30 * 86400) == []


def test_under_way():
    s = snap(MAINT, now="2027-01-02T09:00:00")
    (e,) = maintenance.effects(s, "orfoz", 120)
    assert "under way until 2027-01-03 18:00" in e["effect"] and "no job starts" in e["effect"]
    (p,) = maintenance.effects(snap(PROJECT), "barbun-cuda", 120)
    assert "reservation projx under way" in p["effect"] and "on the other 1" in p["effect"]
    assert maintenance.effects(snap(PROJECT, me="tester\nprojx\n"), "barbun-cuda", 120) == []


def test_the_shorter_time_limit_is_offered_only_when_it_helps():
    s = snap(MAINT, now="2027-01-02T07:55:00")
    (e,) = maintenance.effects(s, "orfoz", 3600)
    assert "time limit under" not in e["effect"]


def test_hidden():
    assert not snap(MAINT).hidden
    sec = sections()
    sec["RESVHIDDEN"] = ""
    assert maintenance.parse(sec).hidden
