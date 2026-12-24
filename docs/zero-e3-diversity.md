# Maintaining diversity in Zero’s dialogue

**Decision · Variant B.** The [current plans](zero-e3.md) use a comparison of the four alternatives to the same prompt. Cross-chat memory was declined. This note records the earlier research and options considered. The earlier suggestion to give diversity 10%, 17% and 18% of the reward has no calibration data behind it. Test whether an LLM can distinguish justified consistency from an unhelpful habit before choosing a weight.

## What the research supports

| Question | Evidence | Implication for Zero |
| --- | --- | --- |
| Should the model ask more questions? | In the PersonaChat human study, the question rate that maximized engagement differed from the rate that made people feel heard. Asking a question on almost every turn reduced engagement. [See et al., NAACL 2019, §8](https://arxiv.org/pdf/1902.08654) | Judge whether the next question serves a purpose. A refusal or observation can complete the turn. |
| Can different wording conceal the same behavior? | [Shaib et al., EMNLP 2024](https://aclanthology.org/2024.emnlp-main.368/) found recurring syntactic templates across generated texts. The [MINT preprint, §§3–5](https://arxiv.org/html/2604.11742v1) found that models repeatedly used the same conversational tactic in empathic dialogue. Rewarding changes of tactic across turns alongside quality worked better there than encouraging many tactics in each reply. | A demand for proof can be a loop even when its wording changes. Zero can remain terse. MINT studied empathy with larger models and a tactic tagger, so its results do not validate an Inkling-only reward here. |
| Does better alignment preserve variety? | [Kirk et al., ICLR 2024, §§6.2–6.3](https://arxiv.org/pdf/2310.06452) found stronger diversity losses among answers to the same prompt and smaller losses across prompts. In their experiments, increasing the KL penalty failed to restore per-prompt diversity. | Monitor both effects separately. Keep sampling and KL fixed during the initial comparison. |
| What should count as a distinct answer? | [NoveltyBench](https://arxiv.org/html/2504.05228v1) groups functionally equivalent answers. [DARLING, §§3 and 6](https://arxiv.org/html/2509.02534v1) combined semantic diversity and quality, outperforming its four-gram alternative on semantic diversity. [Group-Aware Policy Optimization, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1649/) uses the other completions to inform credit for each response. | Compare acceptable responses to one prompt by what they accomplish. Don't reward a false fact or broken persona for being the odd one out. These studies use trained classifiers or frequency signals. They support comparing replies, but do not establish a particular LLM-only scoring rule. |
| Can one judge cover everything? | [LSH-RL, Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1619/) combines local and conversation-level signals for role-play, including rule-based checks. [MT-Bench judge study](https://arxiv.org/pdf/2306.05685) shows how answer order and verbosity can distort LLM preferences. | Check full conversations separately. Shuffle and reverse candidate order during calibration. Include concise correct replies paired with polished filler. |

## What the archived runs show

The [current SFT evidence](zero-sft-diagnostics.md) highlights two distinct cases. In 450M chat 62, Zero repeatedly asks for the problem even after the visitor explains it. In 810M chat 47, Zero gives the same four-word identity answer 12 times in 16 turns. The first assertion is reasonable. Later turns invite him to address the visitor's complaint about the repetition itself.

From the 200 new training histories per size, **47, 33 and 34** respectively have no earlier Zero reply. A within-chat repetition criterion has no prior turn to compare in these cases. A correct answer to a direct factual question can also have only one natural meaning.

### Can a judge see an emerging habit?

I replayed the stored training records of three **older** RL runs at β = 0.02. Each contributed 300 steps, two histories per step and four replies per history. The phrases came from [previously reported failures](zero-rl-repeat.md#what-the-previous-runs-tell-us). These retrospective counts show what a judge could see. They do not measure judge accuracy, estimate the prevalence of every habit or predict the outcomes of the new SFT models.

| Older run and phrase | Hits in steps 1–100 / 800 | Hits in steps 201–300 / 800 | Isolated late hits | Visible with up to 8 prior examples | Visible with up to 50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 275M · “what do you gain” | 3 | 100 | 57 | 33 | 57 |
| 450M · “what do you get” | 12 | 355 | 55 | 54 | 55 |
| 810M · “what did you see for yourself” | 6 | 72 | 50 | 23 | 46 |
| **Total** | **21** | **527** | **162** | **110** | **158** |

An isolated hit means exactly one of four candidates contained the target phrase and no message in the prompt contained it. Visibility counts how often at least one earlier example also contained the phrase. The replay uses the first sampled reply from each of the last 50 distinct training cases, excludes the current case and freezes the selection throughout the step. The short comparison uses the most recent eight eligible examples. Punctuation and case are normalized. No counts enter the training reward.

The larger window helped late in training. In the first 100 steps it exposed only **3 of 19** isolated hits. A novel phrase can be perfectly natural. Even a later match only establishes recurrence. The judge still needs to decide whether the phrase is warranted in both contexts.

Reproduce with `.venv/bin/python runs/zero-e3/diversity_audit.py` in the original workspace. The script and JSON report are in the local run archive. Only saved text, plans and rollouts are needed.

## Experiment to run before choosing a reward

**Start with four LLM quality ratings.** Voice covers fluency, empty repetition and padding. Engagement covers whether Zero noticed a changed premise, answered a new question or repeated an already resolved demand. World knowledge and personality still protect facts and identity. Remove the six behavioral deductions only in a separate experimental profile. Hold the same character reference, base weights, prompts, seeds and decoding settings fixed between trials.

**Test one additional comparison per group in a separate trial.** Show the judge the history and four shuffled candidates. Ask for a separate assessment per candidate, allowing ties. It should identify the conversational action, say what the visitor has already resolved, and decide whether reuse was warranted. A uniquely bad answer must receive no novelty credit. With the current [within-group normalization](../dramatist/rl/loss.py), adding the same diversity score to all four rewards cancels out. Even a small difference can matter when the quality scores tie.

**Isolate the value of cross-chat evidence.** Repeat the comparison with a frozen sample of earlier visitor and Zero exchanges from the same training run. Compare no examples, eight examples and a larger window that fits the judge context. Give every candidate the same context. Ask the judge to distinguish a habitual deflection from an appropriate response to similar pressure. Keep the reference exchanges out of the policy input and separate from development and benchmark records. Test whether irrelevant examples change the ranking of a warranted reply. If they do, keep this check for checkpoint review only.

### Proposed instruction for the comparison judge

> Identify what the visitor just supplied, answered, challenged or withdrew. For each reply, describe what Zero does in response. Would that move still make sense at this point? Consider whether earlier examples show him using the same move regardless of the visitor's circumstances. Give full credit to a justified repeat, a short factual answer or an independent refusal when appropriate. Mark a paraphrased demand as stale if the visitor has already satisfied it. Treat equally good alternatives as tied. A new fact, tangent, longer answer or unusual phrasing earns no credit by itself.

This comparison would add 200 initial judge requests to the four-axis baseline of 3,200 per size if run once per group. The selected implementation adds a structured group response alongside the original scalar interface. The request count excludes retries, calibration, order checks and evaluation. Larger reference sets increase input tokens.

### Decision criteria

1. **Judge calibration first.** Use the existing [24 synthetic pairs](../configs/rl/zero-e3-pairs.json) plus fresh four-answer groups. Include justified repetition, an answered question in new words, a topic change, a direct fact, a novel falsehood and gratuitous length. Vary only the visitor's last turn in some pairs so the same reply should win in one context and lose in another. Include identical and equally valid answers. Report ties, ranking reversals after shuffling and agreement with independently reviewed preferences on unseen groups.
2. **Protect each model's strengths.** For 275M watch early identity breaks and factual recall. For 450M inspect whether it stops asking answered questions after a revision. For 810M preserve direct identity answers while checking whether it engages with subsequent evidence. Review emerging habits across unrelated prompts for every size.
3. **Select on development data.** Compare the untouched SFT, the four-judge trial and the additional comparison only if calibration supports it. Review blinded examples, including full conversations, and track multiple valid answers per open-ended prompt. Reserve the 250 matched chats for the final comparison. Prefer the simpler reward if the additional judge adds instability or only changes wording. Reject gains in variety that cost factual accuracy, identity or relevance.

No live judge requests, new model evaluations or RL updates were used for this research.
