# Default conversation partner

Copy this directory to create another partner profile. Select it with
`--partner-profile NAME` on generation and evaluation. The separate
`--partner MODEL` option selects the chat model.

Generation samples attitudes and goals, uses `articulate.md` to request
a private goal, and fills `system.md` with that goal, attitude and persona.
`partner.json` controls the pool size and probability of a bare opener.

Evaluation uses its own system prompt, goals, strategies and task domains.
The character supplies the pronouns for the evaluation templates.
