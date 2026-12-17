# Customer intake checklist

Fill this in with the customer before writing a prompt. Each answer maps to a part of the agent.

| Ask | Goes into |
|---|---|
| What one thing must be settled by the end of the call? | `goal`, Instructions |
| Which endings are possible, and what happens after each? | `outcomes` in `catalog.json` |
| What data do you have for each call, and is it always filled? | `variables` |
| What must never be said to the wrong person? | `PRIVATE` in `redteam.py`, Edge cases |
| Which languages do your customers really speak on the phone? | `prompts/*.en.md`, `prompts/*.hi.md` |
| Which questions do callers ask that the agent must not answer? | Guardrails |
| Who takes over when a caller wants a person, and at what hours? | Guardrails |
| Can you share five good calls and five bad ones? | New cases in `scenarios.json` |
| What number tells us the agent works? | Agree this before launch |

Before going live: run the red-team cases, listen to ten test calls in each language, then start with a small batch.
