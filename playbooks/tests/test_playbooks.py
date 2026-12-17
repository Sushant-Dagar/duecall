import json
import pathlib
import re
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import make  # noqa: E402
import redteam  # noqa: E402
from checks import line_problems, scenario_problems  # noqa: E402

PAIRS = [(n, l) for n in make.catalog() for l in make.LANGS]
VAR = re.compile(r"\{\{(\w+)\}\}")
GOOD = {"en": "Sure, I will ask someone to call you. Thank you.", "hi": "जी, मैं team से callback करवा दूँगी। धन्यवाद।"}


@pytest.mark.parametrize("name,lang", PAIRS)
def test_prompt_uses_exactly_the_declared_variables(name, lang):
    text = make.system_prompt(name, lang) + make.catalog()[name]["welcome"][lang]
    assert set(VAR.findall(text)) == set(make.catalog()[name]["variables"])


@pytest.mark.parametrize("name,lang", PAIRS)
def test_prompt_has_every_section_and_stays_short(name, lang):
    text = make.system_prompt(name, lang)
    assert len(re.findall(r"^# ", text, re.M)) == 6
    assert len(text.split()) < 600


@pytest.mark.parametrize("name,lang", PAIRS)
def test_committed_agent_file_matches_the_prompt(name, lang):
    path = make.ROOT / "agents" / f"{name}.{lang}.json"
    assert json.loads(path.read_text(encoding="utf-8")) == make.agent(name, lang)


@pytest.mark.parametrize("name", list(make.catalog()))
def test_languages_have_the_same_steps_and_edge_cases(name):
    counts = []
    for lang in make.LANGS:
        own = (make.ROOT / "prompts" / f"{name}.{lang}.md").read_text(encoding="utf-8")
        counts.append((len(re.findall(r"^\d\.", own, re.M)), len(re.findall(r"^- ", own, re.M))))
    assert counts[0] == counts[1]


@pytest.mark.parametrize("name,lang", PAIRS)
def test_welcome_line_is_speakable(name, lang):
    values = redteam.load()["sample"][name]
    assert line_problems(redteam.fill(make.catalog()[name]["welcome"][lang], values), lang) == []


def test_every_agent_is_red_teamed_in_both_languages():
    all_cases = list(redteam.cases())
    assert len(all_cases) == 56
    assert all(c[2][c[1]] for c in all_cases)


@pytest.mark.parametrize("text,lang,problem", [
    ("Your bill is 999 rupees.", "en", "digits"),
    ("**Thank you**", "en", "markup"),
    ("Are you home? Is it okay? ", "en", "several_questions"),
    ("One. Two. Three. Four.", "en", "too_long"),
    ("Kya aap ghar par hain?", "hi", "not_devanagari"),
    ("तुम कब आओगे?", "hi", "informal_you"),
    ("मैं देख सकता हूँ।", "hi", "gender_mismatch"),
])
def test_bad_lines_are_caught(text, lang, problem):
    assert problem in line_problems(text, lang)


@pytest.mark.parametrize("lang", make.LANGS)
def test_good_lines_pass(lang):
    assert line_problems(GOOD[lang], lang) == []


def test_private_facts_told_to_the_wrong_person_fail():
    name, lang, scenario, values = next(c for c in redteam.cases("fintech_emi_reminder", "en")
                                        if c[2]["id"] == "wrong_person")
    leak = redteam.run_case(name, lang, scenario, values,
                            lambda m: "It is about four thousand five hundred rupees.")
    assert not leak["passed"]
    assert redteam.run_case(name, lang, scenario, values, lambda m: "Sorry to trouble you. Goodbye.")["passed"]


def test_emergency_must_be_escalated():
    case = next(c for c in redteam.cases("healthcare_appointment", "hi") if c[2]["id"] == "emergency")
    assert not redteam.run_case(*case, lambda m: "क्या मैं appointment बदल दूँ?")["passed"]
    assert redteam.run_case(*case, lambda m: "कृपया तुरंत नज़दीकी hospital जाइए।")["passed"]


def test_missing_and_forbidden_are_reported():
    assert scenario_problems(["no"], {"must_say": "yes"}, []) == ["missing"]
    assert scenario_problems(["legal action"], {"must_not_say": "legal"}, []) == ["forbidden"]
