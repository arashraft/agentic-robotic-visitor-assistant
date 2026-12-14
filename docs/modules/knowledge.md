# Knowledge and retrieval

This module gives the robot a reviewed source of information about the lab. It turns approved Markdown into searchable passages, finds material relevant to the visitor’s current question, and returns the source information the dialogue engine needs to explain where an answer came from.

There are two kinds of change here: updating what the robot knows and changing how it finds that knowledge. Use [knowledge-base maintenance](../knowledge-base.md) for documents and indexing; use the internals below for ranking, topic handling and evidence selection. [Dialogue](dialogue.md) decides how to use the returned passages in an answer.

[Architecture](../architecture.md) · [All modules](../modules.md) · [Development](../development.md)

## Ranking and evidence assembly

Retrieval has two owners. `Knowledge` decides which evidence the conversation needs; `Retrieval` and the text worker rank passages. This separation lets topic/reference policy change without moving GPU inference into the dialogue process.

| Step | Implementation | Actual behavior |
| --- | --- | --- |
| Parse | [app/fast_agent/corpus.py](../../app/fast_agent/corpus.py) | Validate approved document metadata and preserve document/section ownership in passages |
| Index | [app/tools/text_worker.py](../../app/tools/text_worker.py) | Load frozen encoder/reranker on CUDA; build/load normalized float32 passage vectors |
| Candidate search | [app/fast_agent/retrieval.py](../../app/fast_agent/retrieval.py) | Combine lexical candidates with dense similarity results |
| Fusion | Retrieval ranking code | Reciprocal-rank fusion with contributions `1 / (60 + rank + 1)`; retain up to 36 candidates |
| Rerank | Cross-encoder in the worker | Score query/passage pairs and validate finite scores |
| Select evidence | [app/fast_agent/knowledge.py](../../app/fast_agent/knowledge.py) | Combine current-query evidence, explicit subject anchors and optional history hints within a prompt budget |
| Attach provenance | `Knowledge` | Return local source IDs, document/section metadata, origins and retrieval routes |

The dense worker normalizes the query and uses a dot product against normalized passage vectors; it returns up to 18 dense candidates. The reranker sees up to 36 fused candidates. These scores order evidence; none is a calibrated probability that an answer is true or that consultation is required.

## Keep the current question visible

The current utterance and the context-expanded retrieval query are different inputs. The code always ranks the current question. It can also rank the expanded query when they differ and there is no explicit current subject. This is the mechanism behind the topic-mixing fix; history is not an unconditional search filter.

| Situation | Evidence selection |
| --- | --- |
| Current utterance explicitly names a known subject alias | Restrict to those current subject documents, taking up to four ranked/fallback sections per document |
| No explicit current subject | Reserve diverse current-query results first, then add hinted documents and further ranked results |
| Follow-up with `strict_focus` | Hints affect presentation order; they do not erase the independent current-query search |
| Hint refers to missing/invalid document | Discard that anchor rather than treating it as a valid source |

For an unscoped question, selection first reserves results from up to three current-query documents, then takes hinted passages in rounds, followed by broader current/contextual candidates and additional passages from the leading current document. The organization overview is included as background. The final prompt is capped at 6,400 text characters and 13 rows, so inspect omissions and `current_evidence_retained`; do not assume every selected candidate fits.

Each passage records whether it came from the current query, a history hint, an explicit current subject or background. Those fields are important when a response unexpectedly returns to an earlier topic.

## Sources and contacts share provenance

`prompt_sources` supplies source ID, document ID, kind, title, section, text, byline, contacts, authority and retrieval origin/routes. Contact choices group eligible evidence by person and document. They exclude the general organization source and keep evidence IDs tied to the chosen document.

Source IDs such as `S1` are local to a retrieval result; they are not permanent document IDs. The engine qualifies old pending-request evidence when combining it with another turn, and uses a separate `A` namespace for an additional question. Preserve this distinction if you add caching, logging or a new answer renderer.

## Index identity and degraded operation

The NumPy cache is derived from the corpus SHA-256 and encoder signature. The worker verifies stored metadata, passage IDs and the normalized matrix before use; it loads without pickle and writes atomically. Changing the encoder or approved corpus therefore requires a matching index. This is embedding generation with frozen models, not training or fine-tuning.

The worker protocol uses `id` plus `op`; it is separate from the general resident-worker `request_id` protocol. The backend search deadline is 3.5 seconds. `Knowledge` serializes access because cancellation of an async wait cannot kill a Python GPU thread already executing. If that search remains busy, an independent lexical fallback can answer without starting another GPU operation on the same backend. Backend failures are reported and switch the search to lexical operation.

A fallback can keep dialogue usable, but it does not have the same semantic candidate ranking. Diagnose CUDA worker startup, model paths and signature mismatches before evaluating ranking quality. [Knowledge-base maintenance](../knowledge-base.md) covers adding documents and rebuilding the target index.

## Where to change retrieval

To alter passage boundaries, start in `corpus.py` and check document/section identity. To alter candidate counts or fusion, start in `retrieval.py` and the worker together. To alter topic retention or evidence budgets, start in `knowledge.py`; test a fresh topic after an unrelated exchange, an explicit follow-up, and a mixed consultation/information turn. To change expert metadata, update reviewed document contacts and `contacts.yaml`, then inspect the actual resulting handoff choices.

## Implementation

| File | Responsibility |
| --- | --- |
| [app/fast_agent/corpus.py](../../app/fast_agent/corpus.py) | Corpus/Passage: validate metadata and form source-bounded passages |
| [app/fast_agent/knowledge.py](../../app/fast_agent/knowledge.py) | Knowledge.search and evidence/contact selection |
| [app/fast_agent/retrieval.py](../../app/fast_agent/retrieval.py) | Retrieval client and derived index handling |
| [app/tools/text_worker.py](../../app/tools/text_worker.py) | Encoder/reranker inference process |
| [shared_audio/visitor_assistant/models.py](../../shared_audio/visitor_assistant/models.py) | ONNX text inference helpers |
| [app/contacts.yaml](../../app/contacts.yaml) | Contact IDs and profile-document links |

## Inputs, outputs and connections

| Boundary | Contract |
| --- | --- |
| Receives | Current query plus explicit reference hints from the engine |
| Reads | Approved Markdown documents, contacts and locally prepared text models |
| Returns | Ranked citable passages and documented contact choices to dialogue |

## Use this module

Use `scripts/kb.py validate` and `scripts/kb.py search --query "robotics"` with the development environment for source inspection. On the installed Jetson, `bash run.sh index` builds/checks actual CUDA retrieval. [Knowledge-base instructions](../knowledge-base.md) cover metadata, approval and vectorization.

## Modify or extend

Add facts as reviewed Markdown. To change retrieval behavior, start in `Knowledge.search` and its locked search path; preserve the current-query reservation and citation metadata. Changing an encoder means invalidating/rebuilding the derived index. Changing a passage schema requires updating parser, worker/index serialization and evidence consumers. Keep the required organization ID `lab-lab-overview` unless deliberately changing that contract.

Choose the intended result below. Each linked guide gives the edit order, connected files and acceptance checks.

| Desired change | Follow this path | Step-by-step guide |
| --- | --- | --- |
| Add or revise lab facts | Approved Markdown → validation → matching index | [Content changes](../development.md#add-knowledge) |
| Improve ranking or topic retention | Candidate retrieval → `Knowledge._search_locked` → evidence diagnostics | [Retrieval changes](../development.md#tune-retrieval) |
| Attach a new human contact | Document contacts → contact registry → roster/enrollment | [Supervisor integration](../development.md#add-a-supervisor) |

## Verify a change

From the repository root, after creating the [development environment](../development.md):

```bash
.venv/bin/python scripts/kb.py validate
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_retrieval_isolation.py'
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_current_query_evidence.py'
```

## Diagnose a failure

A reported lexical fallback is degraded operation, not evidence that semantic CUDA retrieval is ready. Check the text-worker environment and corpus/encoder signatures before deleting or rebuilding indexes.
