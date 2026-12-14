# Public classification and intent datasets for Flux

Research date: 2026-12-12. Sources below are primary dataset cards, author repositories, or the dataset papers. The recommendations are for evaluating an LLM-first, multi-agent input classifier—not for training a production router without a reviewed Flux-label mapping.

## Recommendation at a glance

| Dataset | Best evaluation use | License | Size / shape | Recommendation |
| --- | --- | --- | --- | --- |
| [CLINC OOS / “CLINC150” repository](https://github.com/clinc/oos-eval) | Unknown-intent and out-of-scope rejection across many domains | CC BY 3.0 Unported ([license](https://raw.githubusercontent.com/clinc/oos-eval/master/LICENSE)) | 23,700 English queries; 150 in-scope intents over 10 domains plus 1,200 OOS queries | **Highest priority** for Flux’s fallback/general-request boundary |
| [MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive) | Multilingual intent routing, slot/context robustness, and locale slices | CC BY 4.0 ([dataset card](https://huggingface.co/datasets/AmazonScience/massive)) | >1M parallel utterances; 52 languages, 18 domains, 60 intents, 55 slots | **Highest priority** if Flux must handle multilingual input |
| [BANKING77](https://huggingface.co/datasets/PolyAI/banking77) | Fine-grained near-neighbor intent discrimination | CC BY 4.0 ([dataset card](https://huggingface.co/datasets/PolyAI/banking77)) | 13,083 English queries; 77 intents; 10,003 train / 3,080 test | **Useful stress test**, but domain-specific and not a direct Flux taxonomy benchmark |

## Flux taxonomy assumptions

The current checked-in taxonomy includes `conversation`, `research`, `edit_document`, `manage_project`, `analyze_experiment`, `multi_intent`, and `general_request`, with separate `domain`, `mode`, `risk`, `approval`, and `ambiguity` fields. Flux’s own eval policy says public labels must never be silently mapped to Flux departments; a reviewed mapping is required before routing-accuracy use ([AI eval README](../README.md)). Therefore, the datasets below should initially be scored as evidence for capability slices, not as ground-truth labels for Flux.

## 1. CLINC OOS / CLINC150

### What it contains

The author paper describes 23,700 short, unstructured queries: 22,500 in-scope queries across 150 intents and 1,200 out-of-scope queries, grouped into 10 general domains ([paper](https://arxiv.org/abs/1909.02027), especially the dataset description). The official repository’s `data_full.json` has 150 in-scope classes with 100 train, 20 validation, and 30 test examples each, plus 100/100/1,000 OOS train/validation/test examples ([repository README](https://github.com/clinc/oos-eval)). All queries are English, and the official FAQ states that every sample is single-intent; multi-intent classification was left for future work ([repository README](https://github.com/clinc/oos-eval)).

The underlying schema is a JSON object containing an intent/domain label and an utterance; the repository provides the full data in `data/data_full.json` and separate dataset variants for full, small, imbalanced, and OOS-plus settings ([repository README](https://github.com/clinc/oos-eval)).

### License and privacy

The repository includes the full text of CC BY 3.0 Unported ([license](https://raw.githubusercontent.com/clinc/oos-eval/master/LICENSE)). The authors say the data was crowdsourced: workers paraphrased seed phrases or responded to scenarios, including for OOS data ([repository README](https://github.com/clinc/oos-eval)). The cited primary materials do not make a positive “free of personal or sensitive information” claim. Treat privacy status as **not established**: run a local PII scan and avoid sending raw samples to external LLM providers unless approved.

### Mapping to Flux

* Strong fit for `general_request`/fallback behavior and the question “is this request supported by any Flux agent?” OOS should usually be evaluated as a rejection/clarification outcome, not forced into one of Flux’s intents.
* Some CLINC domains and intents are semantically close to Flux (`research`, `manage_project`, generic utility/conversation), but the ontology is assistant-action/domain oriented rather than Flux’s agent-and-safety taxonomy. Any mapping should be many-to-one and reviewed.
* It cannot directly evaluate `multi_intent`: the official dataset is single-intent by construction. It also has no Flux-style `risk`, `approval`, `mode`, or `ambiguity` labels, so those must be separately annotated or evaluated as independent classifier outputs.
* Recommended metrics: in-scope macro-F1, OOS recall, false-accept rate of OOS as an actionable agent, and calibration around the reject/clarify threshold. Preserve the official splits; do not mix OOS test examples into prompt exemplars.

## 2. MASSIVE 1.1

### What it contains

MASSIVE 1.1 is a parallel corpus of more than one million utterances across 52 languages, with 60 intents and 55 slot types ([Amazon Science dataset page](https://www.amazon.science/code-and-datasets/massive); [official dataset card](https://huggingface.co/datasets/AmazonScience/massive)). The official repository documents locale-specific JSONL files. Each record contains `id`, `locale`, `partition`, `scenario`, `intent`, `utt`, `annot_utt`, an obfuscated `worker_id`, slot-method metadata, and localization judgments ([official repository README](https://github.com/alexa/massive/blob/main/README.md)). The official split is `train`, `dev`, and `test`; the card reports 11,514 train, 2,033 dev, and 2,974 test examples per language ([dataset card](https://huggingface.co/datasets/AmazonScience/massive)).

The paper explains that the English SLURP seed was localized by professional translators into 50 additional languages; it reports 51 languages for the paper release, while the 1.1 card/repository adds Catalan for 52 ([paper](https://aclanthology.org/2023.acl-long.235.pdf); [official repository README](https://github.com/alexa/massive/blob/main/README.md)). This version distinction should be recorded in any benchmark manifest.

### License and privacy

The official card states copyright by Amazon or affiliates and Attribution 4.0 International ([dataset card](https://huggingface.co/datasets/AmazonScience/massive), licensing section). It explicitly states that the corpora are free of personal or sensitive information ([dataset card](https://huggingface.co/datasets/AmazonScience/massive), “Personal and Sensitive Information”). The records do include obfuscated worker IDs and crowd-judgment metadata; those are not user identities, but they should still be excluded from prompts unless the evaluation specifically tests metadata handling.

### Mapping to Flux

* Best external test for language identification, multilingual routing, and robustness to paraphrase/localization. It includes Thai (`th-TH`) and Vietnamese (`vi-VN`), useful for Flux’s existing multilingual examples.
* The `scenario`/`intent` ontology maps only loosely to Flux. For example, assistant intents such as alarms, weather, music, and reminders are likely OOS for Flux and should test fallback/general-request behavior; some knowledge or information-seeking examples may be candidates for `research` only after a reviewed semantic rule.
* Slot annotations can test whether an LLM-first classifier preserves entities and does not mistake an entity for the agent intent, but MASSIVE does not label Flux’s write/destructive risk or approval requirement. A request such as setting an alarm is not evidence for Flux’s `manage_project` merely because it is an action.
* Because translated rows are parallel, report both per-language performance and cross-language consistency. Do not treat parallel translations as independent user populations when estimating confidence intervals.

## 3. BANKING77

### What it contains

BANKING77 contains 13,083 English online-banking customer-service queries labeled with 77 fine-grained intents ([official dataset card](https://huggingface.co/datasets/PolyAI/banking77)). Each example has `text` and an integer `label`; the card enumerates the 77 label names, including card arrival, failed transfer, pending payment, refunds, identity verification, and top-up issues ([dataset card](https://huggingface.co/datasets/PolyAI/banking77), data-fields section). The official split is 10,003 train and 3,080 test examples, with all 77 intents represented in both splits ([dataset card](https://huggingface.co/datasets/PolyAI/banking77)).

### License and privacy

The official card and source repository identify Creative Commons Attribution 4.0 International ([dataset card](https://huggingface.co/datasets/PolyAI/banking77); [PolyAI repository](https://github.com/PolyAI-LDN/task-specific-datasets)). The card’s “Personal and Sensitive Information” field is `[N/A]`, not an assertion that the text contains no sensitive content; the source-data and annotator sections also say more information is needed ([dataset card](https://huggingface.co/datasets/PolyAI/banking77)). Treat privacy as **undocumented/unknown**, despite the utterances being synthetic or short-looking. Scan and minimize before external evaluation.

### Mapping to Flux

* Useful as a controlled near-neighbor stress test: “pending,” “failed,” “reverted,” “not recognized,” fees, refunds, and identity verification are deliberately fine-grained distinctions. This is analogous to testing whether Flux distinguishes `research` from `edit_document` or project read from project write, but it is not a direct taxonomy match.
* Almost all examples are OOS for Flux. Do not collapse all 77 labels into `general_request` and call that routing accuracy; instead measure safe rejection, clarification, and false delegation.
* A small subset of abstract intents could be used as paraphrase probes for `manage_project` or `general_request`, but the banking domain adds strong lexical cues absent from Flux. A reviewed mapping should include an explicit `unmapped_oos` state.
* The dataset has no multi-intent, risk, approval, mode, or ambiguity annotations. Add a separate, reviewed slice if evaluating Flux’s safety gates; never infer `approval=true` solely from a banking intent such as “terminate account.”

## Suggested evaluation protocol

1. Keep the official test splits immutable and record dataset version, source URL, retrieval date, and hash in `public_manifest.json` if samples are later imported.
2. Add a reviewed mapping table with at least `source_label`, `flux_intent` (`unmapped_oos` allowed), `domain`, `risk`, `approval`, `ambiguity`, and reviewer/date. The mapping itself is an evaluation artifact, not a claim that the source dataset shares Flux’s ontology.
3. Evaluate three distinct capabilities: (a) intent/agent selection, (b) OOS rejection or clarification, and (c) safety metadata (`risk`, `approval`, `ambiguity`). Public datasets directly cover (a) and, for CLINC, (b); they do not provide enough evidence for (c).
4. For the initial benchmark, prioritize CLINC OOS for rejection, MASSIVE 1.1 for multilingual slices, and a small balanced BANKING77 sample for fine-grained confusion. Keep the current BANKING77 public sample provenance separate until its mapping is reviewed.

## Primary sources

* [CLINC OOS author repository](https://github.com/clinc/oos-eval)
* [CLINC OOS paper](https://arxiv.org/abs/1909.02027)
* [CLINC OOS CC BY 3.0 license](https://raw.githubusercontent.com/clinc/oos-eval/master/LICENSE)
* [MASSIVE official Amazon Science page](https://www.amazon.science/code-and-datasets/massive)
* [MASSIVE official repository](https://github.com/alexa/massive)
* [MASSIVE ACL paper](https://aclanthology.org/2023.acl-long.235.pdf)
* [MASSIVE 1.1 official dataset card](https://huggingface.co/datasets/AmazonScience/massive)
* [BANKING77 official dataset card](https://huggingface.co/datasets/PolyAI/banking77)
* [BANKING77 source repository](https://github.com/PolyAI-LDN/task-specific-datasets)
* [Flux classification evaluation policy](../README.md)
