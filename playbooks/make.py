"""Build agent JSON from the prompt library.

Output follows the create-agent payload in Bolna's public docs
(https://www.bolna.ai/docs/AGENTS.md). Nothing is sent anywhere by this script.

    python playbooks/make.py          # write playbooks/agents/*.json
    python playbooks/make.py --check  # fail if the committed files are out of date
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).parent
LANGS = ("en", "hi")
VOICE = {
    "en": {"provider": "elevenlabs", "provider_config": {
        "voice": "Angelica", "voice_id": "IkSv4tkouLJ6kYsQA7XD", "model": "eleven_v4_turbo"}},
    "hi": {"provider": "sarvam", "provider_config": {
        "voice": "anushka", "voice_id": "anushka", "model": "bulbul:v2", "language": "hi"}},
}


def catalog() -> dict:
    return json.loads((ROOT / "catalog.json").read_text(encoding="utf-8"))


def system_prompt(name: str, lang: str) -> str:
    own = (ROOT / "prompts" / f"{name}.{lang}.md").read_text(encoding="utf-8").strip()
    shared = (ROOT / f"shared.{lang}.md").read_text(encoding="utf-8").strip()
    return f"{own}\n\n{shared}"


def agent(name: str, lang: str) -> dict:
    meta = catalog()[name]
    return {
        "agent_config": {
            "agent_name": f"{name}-{lang}",
            "agent_welcome_message": meta["welcome"][lang],
            "tasks": [{
                "task_type": "conversation",
                "toolchain": {"execution": "sequential", "pipelines": [["transcriber", "llm", "synthesizer"]]},
                "tools_config": {
                    "llm_agent": {
                        "agent_type": "simple_llm_agent",
                        "agent_flow_type": "streaming",
                        "llm_config": {"provider": "openai", "model": "gpt-4.1-mini",
                                       "max_tokens": 150, "temperature": 0.2},
                    },
                    "synthesizer": {**VOICE[lang], "stream": True, "buffer_size": 250, "audio_format": "wav"},
                    "transcriber": {"provider": "deepgram", "model": "nova-3", "language": lang, "stream": True,
                                    "encoding": "linear16", "sampling_rate": 16000, "endpointing": 250},
                    "input": {"provider": "plivo", "format": "wav"},
                    "output": {"provider": "plivo", "format": "wav"},
                },
                "task_config": {"call_terminate": meta["max_seconds"], "hangup_after_silence": 10},
            }],
        },
        "agent_prompts": {"task_1": {"system_prompt": system_prompt(name, lang)}},
    }


def main() -> int:
    stale = []
    for name in catalog():
        for lang in LANGS:
            path = ROOT / "agents" / f"{name}.{lang}.json"
            text = json.dumps(agent(name, lang), ensure_ascii=False, indent=2) + "\n"
            if "--check" in sys.argv:
                if not path.exists() or path.read_text(encoding="utf-8") != text:
                    stale.append(path.name)
            else:
                path.write_text(text, encoding="utf-8")
    if stale:
        print("Out of date, run make.py:", ", ".join(stale))
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
