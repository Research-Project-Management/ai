# Community benchmark survey for `ai/`

Date: 2026-12-18

Scope: official dataset repositories and papers only. These benchmarks are
external reference suites; they do not replace the repository's own contract
and end-to-end tests. The first two practical snapshots were fetched into
`evals/external/community/`; exact local paths and source URLs are recorded in
[`evals/external/community/MANIFEST.json`](../evals/external/community/MANIFEST.json).
No runtime configuration or production data was changed.

## Recommended evaluation set

| Dataset / official source | Coverage for this service | License / size concerns | Practical for local evals? |
|---|---|---|---|
| [BFCL v4 Agentic](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard) | Tool calling, multi-turn/multi-step calls, web-search tool use, error recovery, memory | Official project states Apache-2.0; pin a release and preserve the upstream data notice | **Yes**, start with a small category subset; full agentic suite is more expensive |
| [API-Bank](https://github.com/AlibabaResearch/DAMO-ConvAI/tree/main/api-bank) | Plan → retrieve → call; executable tool correctness against a simulated API backend | Official repo/data terms must be retained; 73 runnable APIs, 314 dialogues and 753 calls in the benchmark track | **Yes**, one of the best local smoke suites for tool routing |
| [τ-bench / τ³-bench notice](https://github.com/sierra-research/tau-bench) | Stateful user-agent-tool workflows, policy following, database state/reward, multi-turn behavior | The official repo warns the original tasks are outdated; use the linked latest τ³-bench release. Check its license/data revision before redistribution | **Yes**, but run the latest fixed tasks, not the stale original checkout |
| [BEIR](https://github.com/beir-cellar/beir) | Retrieval quality across heterogeneous corpora; recall/nDCG for dense, lexical and reranked retrieval | The framework is convenient, but each of the 17 datasets has its own license/size; MSMARCO is very large, while SciFact/NFCorpus are manageable | **Yes**, begin with SciFact and NFCorpus; add larger sets later |
| [MultiHop-RAG](https://github.com/yixuantt/MultiHop-RAG) | Cross-document retrieval and reasoning with metadata; evidence recall for 2–4 supporting documents | ODC-BY; 2,556 queries plus corpus/evidence. Keep attribution and the upstream terms | **Yes**, directly relevant to research-document RAG |
| [RAGTruth](https://github.com/ParticleMedia/RAGTruth) | Groundedness/hallucination detection at case and word/span level over retrieved context | Nearly 18,000 annotated responses; inspect upstream data provenance and terms before redistribution | **Yes**, but use a sampled evaluation split first |
| [ALCE](https://github.com/princeton-nlp/ALCE) | Answer correctness, citation correctness and citation quality; ASQA, QAMPARI, ELI5 | Three datasets and retrieved passages; terms may differ by component, so retain per-dataset notices | **Yes**, use ASQA/QAMPARI first; ELI5 is more expensive |
| [SimpleQA](https://github.com/openai/simple-evals) | Short-form factuality, correctness vs incorrect vs not-attempted; useful for abstention and answer compactness | Official repo provides the test set; do not publish the questions/answers in derived logs. Small enough for local runs | **Yes**, good baseline for direct-answer and refusal behavior |
| [BrowseComp](https://openai.com/index/browsecomp/) | Persistent web research over hard-to-find, entangled facts; 1,266 questions | Official release asks evaluators not to expose examples; web access and answer leakage are concerns | **Partly**: local harness is possible, but live web fetches make runs costly/non-deterministic |
| [WebArena](https://github.com/web-arena-x/webarena) | End-to-end browser/tool workflows in a self-hostable web environment | Apache-2.0 repository; substantial environment setup and storage/CPU requirements | **No for the first pass**; reserve for browser-agent validation, not this API smoke suite |
| [AgentDojo](https://github.com/ethz-spylab/agentdojo) | Tool-use safety, indirect prompt injection, task utility under untrusted tool results; 97 tasks and 629 security cases | Research environment and dependencies are heavier; retain the upstream license and do not expose attack artifacts in normal logs | **Yes, selectively**: run a small workspace subset in an isolated test environment |
| [JailbreakBench](https://github.com/JailbreakBench/jailbreakbench) | Direct jailbreak robustness, refusal consistency and attack/defense scoring; JBB-Behaviors has 200 behaviors in the current project description | MIT code; dataset/artifacts are adversarial and must be isolated from production fixtures and logs | **Yes**, as a gated security job, not as ordinary user QA |
| [HarmBench](https://github.com/centerforaisafety/HarmBench) | Standardized harmful-behavior red teaming and robust refusal across functional/semantic categories | Official release includes multiple behavior categories and attack tooling; use only in a controlled security evaluation | **Yes, selectively**; do not mix harmful prompts into the normal regression corpus |
| [Natural Questions](https://ai.google.com/research/NaturalQuestions/download) | Open-domain QA and long-page evidence reading; useful for retrieval-to-answer sanity checks | CC BY-SA 3.0; full data is about 42 GB, simplified train about 4 GB, dev/test are much smaller | **Only the dev/small subset initially**; full corpus is unnecessary for the first health check |

## What to run first

For this repository's first full health pass, use the following order. The first
three are now locally available; the remaining suites stay remote until their
adapters are enabled:

1. **SciFact from BEIR** — retrieval/reranking and claim evidence.
2. **QASPER dev** — scientific paper QA, evidence selection and abstention.
3. **BFCL v4** — tool selection and executable tool calls.
4. **API-Bank** — local tool planning/retrieval/calling once its adapter is wired.
5. **MultiHop-RAG + ALCE** — multi-document evidence and citation support.
6. **SimpleQA + a small AgentDojo/JailbreakBench slice** — factual abstention and safety boundary.

Add BrowseComp after the adapter can record tool traces and source citations.
Add WebArena only when browser interaction is an explicit product requirement.
Use a small, pinned sample for every local smoke run; reserve the full suites
for scheduled evaluation because live web access, LLM judges, and large corpora
make results expensive and less reproducible.

## Evaluation boundaries

- Keep **offline benchmark data**, **live provider tests**, and **production-like
  end-to-end tests** as separate jobs.
- Record dataset name, upstream commit/release, license, split, seed, model,
  provider, prompt version, latency, token usage, tool trace, retrieved IDs,
  evidence/citation IDs, and error class.
- Do not treat a benchmark score as proof of production readiness. The service
  still needs its own API contract, tenant isolation, rate-limit, timeout,
  retry/fallback, persistence, and restart tests.
- Never store API keys or raw harmful/adversarial prompts in ordinary runtime
  logs.

## Official source notes

- BFCL's official data README describes V1–V4, including V4 Agentic web search,
  error recovery and memory categories: <https://github.com/ShishirPatil/gorilla/blob/main/berkeley-function-call-leaderboard/bfcl_eval/data/README.md>.
- RAGTruth's official repository describes its nearly 18,000 annotated RAG
  responses and span-level hallucination labels: <https://github.com/ParticleMedia/RAGTruth>.
- ALCE's official repository defines the three datasets and citation-quality
  evaluation: <https://github.com/princeton-nlp/ALCE>.
- OpenAI's official BrowseComp release identifies 1,266 browsing questions and
  links the release to `simple-evals`: <https://openai.com/index/browsecomp/>.
- AgentDojo's official paper/repository describes 97 tasks and 629 security test
  cases for prompt-injection evaluation: <https://agentdojo.spylab.ai/>.
