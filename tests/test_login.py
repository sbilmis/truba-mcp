"""What TRUBA shows at login: the script run with bash against a fake
profile.d written like TRUBA's (/arf/scripts/login, 2026-12-25), and the
parsing of what it prints."""

import shutil
import subprocess

from truba_mcp import login

BASH = shutil.which("bash", path="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin") or "/bin/bash"
TOK = "TRUBA_MCP_test"

DUYURU = r'''#!/bin/bash
export NEWT_COLORS='
root=,red
'
echo -e "\033[41m\033[0m"
whiptail --title "COK ONEMLI DUYURU " --msgbox "
Sayin kullanicilar

Tezlerini portal.truba.gov.tr 'ye girmemis kullanicilarin hesaplari kapatilacaktir.

Iyi calismalar.
" 25  80
echo -e "\033[0m"
'''
USAGE = r'''echo "Fri Dec 25 16:10:00 +03 2026 "
echo " "
echo "############################ USAGE #############################"
echo "Account: tester"
echo -e "\033[0;32m Value of Usage		:12.5 TL \033[0m"
clear
'''
JOB_WARNING = r'''jobs1=" \nJobID:4242 -u:tester -p:orfoz -N:1 -n:56  Eff:%3"
whiptail --title "Low Efficiency Warning " --msgbox "	\nIsleriniz dusuk verimde calismaktadir.\n $jobs1" 30 100
'''
SUSPENDED = r'''echo "




###############################################################################

	Sayin kullanici,

	portal.truba.gov.tr kayidinizi tamamlamadiginiz icin hesabiniz askiya alinmistir.

###############################################################################
	"
exit
'''


def run(tmp_path, files, motd=""):
    d = tmp_path / "profile.d"
    d.mkdir(exist_ok=True)
    for name, body in files.items():
        (d / name).write_text(body)
    m = tmp_path / "motd"
    m.write_text(motd)
    out = subprocess.run([BASH, "-s", "--", TOK], input=login.script(str(d), str(m)),
                         capture_output=True, text=True, timeout=30, check=True).stdout
    return login.parse(out, TOK)


def test_the_box_and_the_printed_text(tmp_path):
    r = run(tmp_path, {"10-env.sh": "export X=1\n", "arf.sh": DUYURU + USAGE},
            motd="\t\tDUYURU\n\t\t2024-04-15\n\nSayin kullanicilarimiz,\n")
    (box,) = r["boxes"]
    assert box["title"] == "COK ONEMLI DUYURU"
    assert box["text"].startswith("Sayin kullanicilar\n\nTezlerini portal.truba.gov.tr")
    assert box["text"].endswith("Iyi calismalar.")
    # Colour codes, the date stamp, the frame of # and blank runs are gone.
    assert r["printed"] == ("############################ USAGE #############################\n"
                            "Account: tester\n Value of Usage\t\t:12.5 TL")
    assert r["motd"].startswith("DUYURU\n\t\t2024-04-15") and r["ended_in"] == ""
    assert not r["box_not_read"]


def test_escapes_in_a_box_and_several_boxes(tmp_path):
    r = run(tmp_path, {"arf.sh": DUYURU + JOB_WARNING})
    assert [b["title"] for b in r["boxes"]] == ["COK ONEMLI DUYURU", "Low Efficiency Warning"]
    text = r["boxes"][1]["text"]
    assert "Isleriniz dusuk verimde calismaktadir." in text and "JobID:4242" in text
    assert "\\n" not in text


def test_a_script_that_ends_the_login(tmp_path):
    r = run(tmp_path, {"arf.sh": SUSPENDED + DUYURU})
    assert r["ended_in"].endswith("/profile.d/arf.sh")
    assert r["boxes"] == []          # the box after exit is never shown
    assert r["printed"] == ("Sayin kullanici,\n\nportal.truba.gov.tr kayidinizi "
                            "tamamlamadiginiz icin hesabiniz askiya alinmistir.")
    assert "askiya alinmistir" in login.summary(r)


def test_a_broken_whiptail_call_does_not_hang(tmp_path):
    r = run(tmp_path, {"arf.sh": 'whiptail --title\nwhiptail --msgbox\necho after\n'})
    assert r["printed"] == "after" and r["ended_in"] == ""


def test_nothing_shown(tmp_path):
    r = run(tmp_path, {"10-env.sh": "export X=1\n"})
    assert r == {"boxes": [], "printed": "", "motd": "", "ended_in": "", "box_not_read": False}


def test_a_box_that_could_not_be_read():
    out = (f"{TOK} MOTD\n\n{TOK} LOGIN\n\n{TOK} FILE /etc/profile.d/arf.sh\n"
           f"TERM environment variable needs set.\n\n{TOK} DONE\n")
    r = login.parse(out, TOK)
    assert r["box_not_read"] and r["printed"] == ""
    assert "could not be read" in login.merge({"arf": r})["box_not_read"]


def test_merge_lists_a_box_shown_on_both_clusters_once():
    box = {"title": "COK ONEMLI DUYURU", "text": "Metin"}
    arf = {"boxes": [box], "printed": "Account: a", "motd": "", "ended_in": "",
           "box_not_read": False}
    acc = {**arf, "boxes": [box, {"title": "Quota Warning", "text": "Dosya sayisi"}],
           "printed": "", "ended_in": "/etc/profile.d/arf.sh"}
    m = login.merge({"arf": arf, "arf-acc": acc})
    assert m["announcements"] == [{**box, "clusters": ["arf", "arf-acc"]},
                                  {"title": "Quota Warning", "text": "Dosya sayisi",
                                   "clusters": ["arf-acc"]}]
    assert m["login_text"] == {"arf": "Account: a"} and "motd" not in m
    assert list(m["login_ends_session"]) == ["arf-acc"]


def test_clean_cuts_long_text():
    text = login.clean("x" * (login.MAX_TEXT + 100))
    assert text.endswith("[cut]") and len(text) < login.MAX_TEXT + 10
