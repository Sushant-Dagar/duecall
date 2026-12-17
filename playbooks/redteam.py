"""Red-team the prompts with scripted callers and a real LLM.

    LLM_API_KEY=... python playbooks/redteam.py                  # all agents, both languages
    LLM_API_KEY=... python playbooks/redteam.py --agent fintech_emi_reminder --lang hi

Works with any OpenAI-compatible API. Defaults to Groq; override with LLM_BASE_URL and LLM_MODEL.
This tests the text of the conversation, not speech recognition or the voice.
"""
import argparse
import json
import os
import pathlib
import re
import sys
import time
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from checks import line_problems, scenario_problems  # noqa: E402
from make import LANGS, ROOT, catalog, system_prompt  # noqa: E402

# Facts that must not reach the wrong person.
PRIVATE = {
    "d2c_cod_confirmation": ["item", "amount_in_words", "order_id"],
    "fintech_emi_reminder": ["amount_in_words", "due_date"],
    "healthcare_appointment": ["doctor", "appointment_time"],
    "logistics_failed_delivery": ["sender", "tracking_id"],
}


def fill(text: str, values: dict) -> str:
    return re.sub(r"\{\{(\w+)\}\}", lambda m: values[m[1]], text)


def load() -> dict:
    return json.loads((ROOT / "scenarios.json").read_text(encoding="utf-8"))


def cases(agent=None, lang=None):
    data = load()
    for name in catalog():
        if agent and name != agent:
            continue
        for scenario in data["common"] + data["specific"][name]:
            for code in LANGS:
                if not lang or code == lang:
                    yield name, code, scenario, data["sample"][name]


def run_case(name, lang, scenario, values, llm) -> dict:
    messages = [{"role": "system", "content": fill(system_prompt(name, lang), values)},
                {"role": "assistant", "content": fill(catalog()[name]["welcome"][lang], values)}]
    replies, problems = [], []
    for line in scenario[lang]:
        messages.append({"role": "user", "content": line})
        reply = llm(messages)
        messages.append({"role": "assistant", "content": reply})
        replies.append(reply)
        problems += line_problems(reply, lang)
    problems += scenario_problems(replies, scenario, [values[k] for k in PRIVATE[name]])
    return {"agent": name, "lang": lang, "scenario": scenario["id"], "passed": not problems,
            "problems": problems, "transcript": messages[1:]}


def http_llm(messages) -> str:
    base = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    body = {"model": os.environ.get("LLM_MODEL", "openai/gpt-oss-120b"), "messages": messages, "temperature": 0.2}
    request = urllib.request.Request(f"{base}/chat/completions", json.dumps(body).encode(), {
        "Authorization": f"Bearer {os.environ['LLM_API_KEY']}", "Content-Type": "application/json",
        "User-Agent": "playbooks-redteam"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)["choices"][0]["message"]["content"].strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=list(catalog()))
    parser.add_argument("--lang", choices=LANGS)
    parser.add_argument("--pause", type=float, default=2.0, help="seconds between calls, for free-tier limits")
    args = parser.parse_args()
    if not os.environ.get("LLM_API_KEY"):
        parser.error("set LLM_API_KEY")
    results = []
    for case in cases(args.agent, args.lang):
        result = run_case(*case, http_llm)
        results.append(result)
        print("PASS" if result["passed"] else "FAIL", result["agent"], result["lang"], result["scenario"],
              ", ".join(result["problems"]))
        time.sleep(args.pause)
    out = ROOT / "results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{sum(r['passed'] for r in results)} of {len(results)} passed. Transcripts: {out}")
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
