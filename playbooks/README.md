# Voice agent playbooks

Ready-to-adapt prompts for four common Indian phone calls, each in English and Hindi, with red-team cases.

| Playbook | Industry | What the call settles |
|---|---|---|
| `d2c_cod_confirmation` | D2C | Confirm a cash-on-delivery order before it ships |
| `fintech_emi_reminder` | Fintech | Remind about an EMI and note when it will be paid |
| `healthcare_appointment` | Healthcare | Confirm or move a clinic appointment |
| `logistics_failed_delivery` | Logistics | Agree a new slot after a failed delivery |

`agents/` holds each one as a create-agent payload, laid out like the example in
[Bolna's public docs](https://www.bolna.ai/docs/AGENTS.md).

## How the prompts are written

- **One job per call.** Five steps at most, and every call has a short list of possible outcomes.
- **For the ear.** Two short sentences, one question at a time, amounts in words.
- **Hindi is written, not translated.** Devanagari script, common English words left in English ("order", "payment"),
  always "आप", and feminine verb forms to match the voice.
- **Private by default.** Nothing about an order, loan or appointment is said until the right person confirms.
- **Shared rules live in one place** (`shared.en.md`, `shared.hi.md`), so one fix reaches every agent.

## Use it

```bash
python playbooks/make.py                 # rebuild agents/*.json after editing a prompt
pytest -q playbooks/tests                # offline checks, no key needed
LLM_API_KEY=... python playbooks/redteam.py   # 28 test calls in each language, against a real LLM
```

The red-team callers try the things that break agents: wrong person, sharing an OTP, prompt injection, "never call me
again", asking for a human, plus two cases for each industry, such as a medical emergency or an EMI already paid.

Starting with a new customer? Use [INTAKE.md](INTAKE.md).

## Limits

- The agent files have not been run on a live Bolna account yet. Check the voice and model names before using them.
- The offline tests check the files and the scoring rules. How well an LLM follows the prompts is only measured by
  `redteam.py`, and no results are published here yet.
- Red-teaming is text only. It does not test speech recognition, accents or the voice.
- The welcome line names the company before the person is verified. For a sensitive clinic or lender, use a neutral name.
- Hindi lines should be read aloud by a native speaker before launch.
