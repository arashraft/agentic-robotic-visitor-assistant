# Create and vectorize the knowledge base

The source of dialogue knowledge is `app/knowledge/**/*.md`, with supervisor profiles in `app/contacts.yaml`. The bundled corpus has 42 documents and 77 passages. It is a lab-specific example with actual research summaries and contacts, not a generic fabricated dataset.

## Add a document

Copy `examples/knowledge/new-project.md` into the appropriate `app/knowledge` folder. Give it a unique stable `id`, real source, title, review date and body. Keep `status: draft` while writing; change it to `approved` only after reviewing the claims. Draft and archived documents are excluded from retrieval.

```yaml
---
id: project-example
title: Example project
kind: project
source: https://example.org/replace-with-the-real-source
reviewed: '2026-12-01'
status: draft
contacts: [arash]
tags: [robotics]
---
```

Write factual paragraphs under meaningful Markdown headings. The parser creates bounded passages inside source/section boundaries and retains file/line/source references. Headings and paragraphs are more useful than a single large unstructured block.

Allowed document kinds are `paper`, `project`, `profile`, `policy`, `technical`, `organization` and `demo`. Optional metadata includes `expires`, `aliases`, `tags`, `locator`, `byline`, `contacts` and `authority`. Administrative `authority` belongs only on a policy document. Dates must use `YYYY-MM-DD`; expired or future-reviewed evidence is not active. Duplicate IDs/YAML keys, unknown metadata and linked sources are rejected.

**Keep an active organization record with ID `lab-lab-overview`.** This is a specific contract in the `fast_agent/knowledge.py`, not an arbitrary organization-document lookup. If adapting the project, change the record's content/source to your organization while preserving the ID, or deliberately refactor and test that contract.

Contacts must match `contacts.yaml`. The current roster/launcher supports `arash` and `fallah`. Profile document links should identify real KB records. Expertise comes from documented contacts; availability comes from the session, and identity comes from enrollment. Adding a new supervisor ID needs coordinated CLI/roster/integration changes; editing one YAML entry is insufficient.

## Validate before indexing

From the repository:

```bash
.venv/bin/python scripts/kb.py validate
.venv/bin/python scripts/kb.py search --query "What does the lab work on?"
```

The second command deliberately performs **lexical-only evidence inspection** without an LLM or GPU. It prints passages and provenance; it is not a test of dense retrieval.

For a deployed copy:

```bash
/mnt/nvme/projects/go1_langgraph/go1_dialogue_reference_r2/.venv/bin/python scripts/kb.py validate --app /mnt/nvme/projects/go1_langgraph/go1_fast_robot_r1
```

Run that command from the repository directory. Update only your intended deployed knowledge files after review; the source installer will not overwrite an existing deployment.

## Build the actual vector index

On the Jetson, after model preparation:

```bash
cd /mnt/nvme/projects/go1_langgraph/go1_fast_robot_r1
bash run.sh index
bash run.sh chat --available arash --switch-model
```

`index` calls the retrieval worker with CUDA required. Expect `RETRIEVAL_READY` and both text sessions reporting CUDA providers. If the index command fails, resolve that failure before declaring semantic retrieval ready. A chat session may fall back to lexical retrieval with an explicit warning; that is degraded operation, not a passing GPU-index test.

```mermaid
flowchart TD
    A[Reviewed Markdown] --> B[Passages and source references]
    B --> C[Lexical index]
    B --> D[Frozen encoder vectors]
    Q[Current visitor question] --> C
    Q --> D
    C --> E[Rank fusion]
    D --> E
    E --> F[Cross-encoder reranking]
    F --> G[Evidence and contact selection]
    G --> H[Answer or bound supervisor request]
```

The bi-encoder creates normalized vectors. The runtime combines dense and lexical candidates, reranks query/passage pairs with the cross-encoder, then supplies selected evidence and citations to the dialogue engine. The model weights are frozen: indexing is vectorization, not training or fine-tuning.

The private index is `app/var/index/<corpus-hash>-<encoder-signature>.npz` in the deployed application. The metadata binds it to passage IDs, corpus and encoder. Changes rebuild a missing/stale index instead of silently reusing unrelated vectors. Keep generated indexes out of Git.

## Update documents and checksums

The application preflight fingerprints its bundled corpus alongside code. After a reviewed document change in the source repository, run `python3 scripts/update_checksums.py`, rebuild the derived index and run the checks before staging the application. An index rebuild alone does not refresh the source manifest. Do not copy a new checksum over an unexpected installed edit to suppress a mismatch.
