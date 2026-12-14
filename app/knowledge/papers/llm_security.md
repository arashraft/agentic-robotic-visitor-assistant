---
id: papers-llm-security
title: Curvature-Guided Module Localization for Low-Rank Detoxification of Backdoored
  Large Language Models
kind: paper
source: https://arxiv.org/abs/2606.30899v2
reviewed: '2026-10-09'
status: approved
byline: Arash Raftari, Mehrdad Mahdavi, Nathan Blackthorn, Andrew Arash Mahyari (2026)
---

## Curvature-Guided Module Localization for Low-Rank Detoxification of Backdoored Large Language Models
> level: abstract_and_selected_full_text
> locator: Abstract summary
> contacts: arash

The study repairs poisoned language models without retraining the entire network. Activation patching and Fisher/K-FAC curvature information identify influential modules, followed by targeted low-rank updates. Experiments use poisoned Llama-3.2-1B-Instruct variants with triggers at different prompt positions. Yaser Fallah is not an author of this paper.

Limits of this source: Guarantees for every LLM or every unknown trigger.

## Backdoor repair: metrics and experimental limits
> level: abstract_and_selected_full_text
> locator: Sections III-E and IV; Tables I–III
> contacts: arash

TMRR measures malicious responses under triggered input; lower is better. TCBS compares repaired-model triggered outputs with poisoned-model clean-input outputs using BERTScore F1; higher is better. It is a proxy, not a complete utility assessment. Selected modules receive rank-8 LoRA repair while original model parameters and poisoning adapters stay frozen. Outcomes depend on trigger position, module budget and data; the paper does not eliminate every backdoor.

Limits of this source: Guarantees for every LLM or every unknown trigger.

