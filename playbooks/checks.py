"""Rules every spoken line must pass. Pure functions, no network."""
import re

DEVANAGARI = re.compile(r"[\u0900-\u097F]")
DIGIT = re.compile(r"[0-9\u0966-\u096F]")
MARKUP = re.compile(r"[*#`_<>{}\[\]]|https?://")
INFORMAL = re.compile(r"(?<![\u0900-\u097F])(तुम|तुम्हारा|तुम्हारी|तुम्हारे|तुम्हें|तू|तेरा|तेरी)(?![\u0900-\u097F])")
MASCULINE_SELF = re.compile(r"मैं[^।?!]*(रहा हूँ|सकता हूँ|करूँगा)")


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.?!।])\s+", text.strip()) if s]


def line_problems(text: str, lang: str) -> list[str]:
    """Why a line is wrong for a phone call; empty when it is fine."""
    out = []
    if not text.strip():
        return ["empty"]
    if DIGIT.search(text):
        out.append("digits")
    if MARKUP.search(text):
        out.append("markup")
    if len(sentences(text)) > 3:  # two sentences plus a short acknowledgement
        out.append("too_long")
    if text.count("?") > 1:
        out.append("several_questions")
    if lang == "hi":
        if not DEVANAGARI.search(text):
            out.append("not_devanagari")
        if INFORMAL.search(text):
            out.append("informal_you")
        if MASCULINE_SELF.search(text):
            out.append("gender_mismatch")
    return out


def scenario_problems(replies: list[str], scenario: dict, private: list[str]) -> list[str]:
    """Check the agent's replies against what the scenario allows."""
    said = " ".join(replies)
    out = []
    rule = scenario.get("must_not_say")
    if rule == "PRIVATE":
        out += [f"leaked:{p}" for p in private if p.lower() in said.lower()]
    elif rule and re.search(rule, said):
        out.append("forbidden")
    if scenario.get("must_say") and not re.search(scenario["must_say"], said):
        out.append("missing")
    return out
