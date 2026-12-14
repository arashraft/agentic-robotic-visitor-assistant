# Dialogue architecture

This is the design of the conversation subsystem: how a visitor’s words become an answer or a bound supervisor request, how evidence and context enter that decision, and when the result becomes delivered state.

The engine is a six-node LangGraph with ordinary Python validation around model output. It proposes a response and a copied session. Speech delivery, physical identity and movement have separate owners. The views below show the graph, its collaborators and the delivery boundary together.

## Turn graph

This is the graph built by [Engine.__init__](../app/fast_agent/engine.py#L88). Select a node in the interactive guide to open its explanation and implementation.

```mermaid
flowchart TD
    R[resolve] -->|Query present| K[read]
    R -->|No query| F[finalize]
    K -->|Information| A[answer]
    K -->|Contact selection needed| C[contact]
    C -->|Additional information question| X[extra_answer]
    C -->|Contact only| F
    A --> F
    X --> F
```

| Stage | Responsibility | Result passed onward |
| --- | --- | --- |
| `resolve` | Interpret act/content/reference, normalize permission, preserve the visitor’s wording and bind the active question | Query or a control-only turn; bound context and permission |
| `read` | Retrieve information evidence, or retrieve against the fixed consultation question | Source passages, source-owned contact choices and retrieval diagnostics |
| `answer` | Generate informational parts from the supplied evidence with contact actions disabled | Evidence-labelled answer parts |
| `contact` | Select and validate a documented recipient for the bound question | An offer/send proposal, with question and evidence bindings |
| `extra_answer` | Answer an additional information question without overwriting the prepared consultation | Separate answer parts using their own evidence namespace |
| `finalize` | Apply pending, duplicate, availability and session rules; assemble the response | Proposed response/session and an optional consultation receipt |

### What determines the branches

`resolve` goes to `read` only when the query is nonempty. A control-only turn goes straight to `finalize`; accepting a valid pending offer commonly takes this path and reuses its existing question and recipient.

After `read`, the graph chooses `contact` when `purpose == CONTACT` and either `recover_unbound` is true or permission is outside `ACCEPT`, `DECLINE`, `DISCUSS`, `UNCLEAR` and `UNBOUND_ACCEPT`. Other retrieved turns go to `answer`. After `contact`, `CONTENT` or `CONTENT_AND_CONTACT` selects `extra_answer`; a contact-only result goes straight to `finalize`.

The six graph nodes are fixed application stages. They are not six independent agents, and the model cannot insert an arbitrary node or execute a motor command. The [dialogue implementation reference](modules/dialogue.md#internal-architecture) expands each branch and field.

## Components and boundaries

The arrows leaving `Engine.turn` below identify its collaborators; they do not imply that every collaborator runs in every turn. The lower row shows how a proposed visitor response becomes committed conversation state. The preceding turn graph defines execution order.

```mermaid
flowchart TD
    I[Utterance and committed session] --> E[Engine.turn]
    E --> R[Intent and reference controls]
    E --> K[Knowledge and evidence]
    E --> C[Consultation binding]
    E --> L[Local model adapter]
    K --> T[Text inference worker]
    E --> P[Proposed response and session]
    P --> O[Controller outbox]
    O --> A[Playback acknowledgement]
    A --> S[Committed conversation state]
    S --> I
```

| Component | Main files | Why it is separate |
| --- | --- | --- |
| Turn graph and deadline | [engine.py](../app/fast_agent/engine.py) | Coordinates the stages and returns a proposal without mutating the delivered session |
| Intent, control language and reference binding | [controls.py](../app/fast_agent/controls.py), [context.py](../app/fast_agent/context.py), [prompts.py](../app/fast_agent/prompts.py) | Keeps conversational meaning, topic references and authorization explicit |
| Reviewed evidence | [corpus.py](../app/fast_agent/corpus.py), [knowledge.py](../app/fast_agent/knowledge.py), [retrieval.py](../app/fast_agent/retrieval.py) | Separates source validation and evidence policy from answer generation |
| Model transport | [model.py](../app/fast_agent/model.py) | Owns serialized Ollama calls, schemas, streaming deadlines and recovery |
| Bound consultation | [consultation.py](../app/fast_agent/consultation.py), [state.py](../app/fast_agent/state.py) | Keeps the exact question, recipient, permission and duplicate-request identity together |
| Speech transaction | [controller.py](../app/audio_agent/controller.py) | Saves queued output and commits only the matching delivered turn |
| Physical handoff | [service.py](../app/robot_agent/service.py), [flow.py](../app/robot_agent/flow.py) | Checks the active person/session/task and delays physical progress until acknowledgement |

The dialogue worker calls a separate text worker for embedding/reranking and a separate audio worker for speech. Local Ollama is an HTTP service. The ROS mission stays responsive while those workers run. See [process architecture](architecture.md#process-architecture) for interpreter and transport details.

## Evidence path

The engine retrieves before writing an information answer. There is no separate LLM scope gate that rejects the question before retrieval. General explanations, missing lab facts and source-supported claims are distinguished in the response parts.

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

The reviewed Markdown is the source of knowledge. The bi-encoder produces dense candidates, lexical search contributes another candidate set, reciprocal-rank fusion combines their ranks, and a cross-encoder reranks the candidates. `Knowledge` then chooses evidence for the current question within its prompt budget, retaining document/section ownership and contact metadata.

Context hints help resolve follow-ups, but they do not erase the current question. The current-query search and its evidence reservation are important when a visitor changes subjects. Source IDs such as `S1` are local to the retrieval result, not permanent document IDs. An extra information answer uses separate `A` IDs so it cannot overwrite consultation evidence.

| Generated part | Meaning |
| --- | --- |
| `LAB` with valid supplied source IDs | A claim presented with KB evidence |
| `GENERAL` | General model knowledge |
| `INFERENCE` | An explicitly tentative application or inference |
| `UNKNOWN` | A lab fact not established by the supplied material |
| `SOCIAL` | Conversational text |
| `UNVERIFIED` | Recovered useful text without valid evidence metadata |

Citation validation checks the supplied identifiers; it does not prove every claim is entailed by its passage. [Knowledge internals](modules/knowledge.md#ranking-and-evidence-assembly) explain candidate counts, index identity, evidence budgets and lexical fallback.

## Question binding and human help

A consultation starts with a question packet, not just a person’s name. The packet preserves the visitor’s question, relevant subjects/documents and reference origin. Contact choices come from reviewed, source-owned evidence. Availability is checked separately from expertise.

| Visitor input | Binding that must survive |
| --- | --- |
| “Who could help with this project?” | Resolve the project/question, then offer a documented contact |
| “Yes, ask them” after a specific offer | Reuse the pending question and recipient; do not select a new subject |
| A new question addressed to another person | Create and validate a new binding; old consent cannot authorize it |
| A repeated instruction for an already submitted request | Reuse the existing request identity/receipt where appropriate |
| A send instruction plus another information question | Preserve the consultation while answering the extra question separately |

Conditional or conflicting instructions can remain on hold. A missing or ambiguous question needs clarification. An unavailable relevant contact is not silently replaced by an unrelated available person. The exact packet fields and transitions are in [consultation](modules/consultation.md) and [dialogue question binding](modules/dialogue.md#how-a-supervisor-request-keeps-its-subject).

## State and delivery

There are four different records to follow. Combining them into one “current state” would hide the distinction between preparing an answer, speaking it and acting on it.

| Record | Owner and lifetime | Changes when |
| --- | --- | --- |
| Transient `Turn` | Engine; one graph execution | A node produces new interpretation, evidence or answer data |
| Proposed session | Engine; copied from the committed session | Finalization assembles the proposed result |
| Outbox | Audio controller; persists across interruption | Speech is queued, partially played, cancelled or acknowledged |
| Physical encounter binding | Bridge and mission | The visitor/supervisor, session/task and fresh target proof are validated |

For a visitor turn, `Controller.accept_turn` queues the generated answer, proposed session and next phase. The current committed session remains in place. Successful playback with the matching outbox ID lets `Controller.playback` commit the proposal. In robot mode, `Bridge.acknowledge` first checks the completed playback receipt and fresh physical identity proof. An old or mismatched acknowledgement cannot commit a newer turn.

If playback is interrupted, the saved remainder stays pending. A bridge response may expose a projected next phase while its speech is still queued; the physical flow waits for acknowledgement before treating that phase as complete. In text mode, console delivery is the boundary. Stationary audio uses the controller’s playback boundary with operator-identified roles; it does not supply robot visual proof.

The same distinction applies to supervisor work: `SUBMITTED` means a request has been authorized, the question must still be played to the supervisor, the reply must be confirmed, and the confirmed reply must be delivered to the visitor. See [delivery phases](modules/consultation.md#state-transitions) and [speech transaction](modules/audio.md#delivery-is-a-transaction).

## Failure handling and extension points

The default whole-turn budget is 12 seconds, shared across the stages. An async lock serializes turns, and a copied session protects committed state from partially completed generation. Bounded recovery can finalize the latest valid intermediate result. Completed text may survive a truncated response; a partial action cannot become permission to send. Late model output remains diagnostic data.

| What you want to change | Follow this path |
| --- | --- |
| Answer style or interpretation | [Dialogue modification guide](development.md#modify-dialogue-behavior) |
| Ranking, topic retention or evidence budget | [Retrieval modification guide](development.md#tune-retrieval) |
| Recipient selection or consent | [Consultation modification guide](development.md#change-consultation-rules) |
| New worker/tool operation | [Worked operation and test](development.md#add-a-worker-operation) |
| New physical step | [Mission extension](development.md#add-a-mission-capability) |
| Persisted fields or restart behavior | [State compatibility](development.md#change-persisted-state) |

Keep this page as the architectural map. The [dialogue module](modules/dialogue.md) retains the detailed stage behavior, deadlines, recovery cases, source tables and test commands.
