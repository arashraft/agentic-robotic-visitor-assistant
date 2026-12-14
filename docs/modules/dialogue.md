# Dialogue engine

The dialogue engine turns a visitor’s words into a proposed answer or a specific request for human help. It keeps the current question, earlier context, supporting documents and permission to consult someone separate, so a follow-up can continue the conversation without silently changing the task.

Start here when changing what the robot understands or says. [Knowledge retrieval](knowledge.md) supplies the evidence; [consultation](consultation.md) binds a question to a contact; [speech and audio](audio.md) commits the proposed conversation state after playback. The graph below shows how those decisions are ordered. The dedicated [dialogue architecture page](../dialogue-architecture.md) connects this graph to retrieval, local model calls and speech delivery.

[Architecture](../architecture.md) · [Dialogue architecture](../dialogue-architecture.md) · [All modules](../modules.md) · [Development](../development.md)

## Internal architecture

The engine has six LangGraph nodes. Its job ends with a proposed response and a proposed session. The audio controller decides when that proposal has been delivered and can become committed state. Read [Engine.__init__](../../app/fast_agent/engine.py#L88) for graph construction and [Engine.turn](../../app/fast_agent/engine.py#L1307) for the turn boundary.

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

The graph's `read` branch is precise: it chooses `contact` when `purpose == CONTACT` and either `recover_unbound` is true or permission is outside `ACCEPT`, `DECLINE`, `DISCUSS`, `UNCLEAR`, and `UNBOUND_ACCEPT`. Other retrieved turns go to `answer`. A valid acceptance of a stored pending request usually has an empty query and goes directly from `resolve` to `finalize`; it does not choose the person again.

| Node | Work it owns | Important output |
| --- | --- | --- |
| `resolve` | Interpret the utterance, validate control language, bind references and separate a new question from a handoff instruction | `act`, `content`, `permission`, `reference`, `query`, `handoff_text`, `additional_question` |
| `read` | Search either the information question or an already bound consultation question | `evidence`, `options`, `handoffs`, retrieval diagnostics |
| `answer` | Ask the model for informational response parts using the supplied evidence | `parts`; action is disabled in this writer |
| `contact` | Choose an eligible documented contact for the fixed question, then validate the choice | An offer/send proposal with its question packet and evidence |
| `extra_answer` | Answer the separate information question without replacing the consultation | Additional answer parts with a separate evidence namespace |
| `finalize` | Apply pending-request rules, prevent duplicate tasks, assemble text and update the proposed session | Result plus a copied session; no motor command or physical delivery |

## Follow one turn

Suppose a visitor asks about a lab project. The engine first resolves the question and any reference to earlier conversation. It retrieves relevant passages, writes a response using those passages and returns a proposed session with the answer. The speech controller then owns delivery.

Now suppose the visitor says “Yes, ask them” after a specific consultation offer. The pending record already identifies the question and recipient. The engine can reuse that binding instead of searching for another person. If the visitor introduces a different subject, the old authorization cannot simply be carried over.

These two cases explain the shape of the graph: interpretation establishes what the turn means; retrieval supplies evidence when needed; finalization applies the request and session rules. The exact branches, fields and recovery behavior follow below.

## State belongs to several layers

A useful starting point is [Turn](../../app/fast_agent/engine.py#L27) alongside [new_session](../../app/fast_agent/state.py#L9). They describe different lifetimes.

| Record | Lifetime and owner | Fields to follow |
| --- | --- | --- |
| `Turn` | One graph execution; engine | Current utterance, interpreted decision, deadline, query, evidence, intermediate answer and diagnostics |
| Session | Conversation context passed into/out of the engine | `id`, `available`, `history`, `context`, `pending`, `requests`, `declined`, `ended`, `epoch` |
| Outbox/controller | Durable speech delivery; audio controller | Proposed session, saved text/remainder, outbox ID, next phase and active request |
| Physical encounter | Robot bridge and mission | Visitor identity, selected supervisor, model/gallery binding, session/task IDs and fresh target proof |

`Engine.turn` deep-copies the supplied session and serializes turns with an async lock. This prevents a partly generated answer from mutating delivered state. The graph also keeps a latest intermediate state for bounded recovery. The controller receives the proposal through `accept_turn`; successful playback commits it through `playback`. The robot adds a target-proof acknowledgement before that commit. See [audio delivery](audio.md#delivery-is-a-transaction) and [physical handoff](mission.md#speech-acknowledgement-and-physical-identity).

Context is deliberately bounded: the engine retains the last four history entries, up to eight declined requests, and small sets of document/related-question anchors. The full diagnostic log is separate from the context fed back to the model.

## Resolve intent, content and reference separately

[Engine.resolve](../../app/fast_agent/engine.py#L143) asks for a structured interpretation rather than a free-text plan. Three decisions matter:

| Decision | Meaning | Examples |
| --- | --- | --- |
| `act` | What the visitor is doing conversationally | `RESPOND`, `RECOMMEND`, `SEND`, `ACCEPT`, `DECLINE`, `DISCUSS`, `HOLD`, `END`, `ACCEPT_AND_END` |
| `content` | Whether there is an information question, a contact request, both, or neither | `CONTENT`, `CONTACT`, `CONTENT_AND_CONTACT`, `NONE` |
| `reference` | Which existing visitor question/subject, if any, is being referenced | `NONE`, `PREVIOUS_REQUEST`, or an enumerated topic/background choice |

The model only selects from references constructed by [choices](../../app/fast_agent/context.py#L6). [bind](../../app/fast_agent/context.py#L58) expands a selected reference into a retrieval hint while retaining the original visitor words as `request_text`. A referenced document is an anchor, not a replacement question. Background references do not impose a document filter. Documents merely mentioned by a generated answer are not automatically the visitor's intended subject.

[normalize](../../app/fast_agent/controls.py#L231) checks the interpretation against explicit clauses in the utterance. This is a hybrid design: the model handles semantic interpretation; Python constrains consent, topic changes and closing behavior. Conditional instructions such as “If it is necessary, ask him” with an unresolved condition, or conflicting control clauses, can produce `HOLD` rather than authorization. An ordinary information question does not become a consultation merely because it mentions a person. When the utterance has a handoff instruction and another question, normalization separates `handoff_text` from `additional_question`.

A malformed interpretation sets `decision_valid` false and uses conservative informational defaults. It does not authorize a handoff or close the visit. Only a valid interpreted closing act drives visit termination; a closing flag emitted by the answer writer is ignored.

## How a supervisor request keeps its subject

The question is fixed before recipient selection. Start with [bind_resolved_question](../../app/fast_agent/consultation.py#L179), then [Engine.read_consultation](../../app/fast_agent/engine.py#L441).

| Binding | Question source | Consequence |
| --- | --- | --- |
| `CURRENT` | A validated topic from the current utterance | Search and choose a contact for this question |
| `PENDING` | The stored offered request | Keep its question and recipient when the visitor accepts that offer |
| `SAVED` | An explicitly referenced earlier visitor question | Carry its document/subject anchors into the request |
| Saved but unresolved | Earlier context exists but the intended reference is not sufficiently resolved | Ask for confirmation of the saved question before sending |
| Missing/invalid | No valid question can be bound | Ask for clarification; do not invent a topic |

A question packet carries `question`, `related_questions`, `documents`, `subjects`, `origin` and, when useful, a bounded previous assistant answer. The previous answer is explanatory context; it is not promoted into reviewed knowledge. A pending request additionally carries its stored request/person binding.

For an explicit acceptance of the same pending offer, `resolve` reuses that stored task. Changing the topic or recipient makes it a new selection problem. A decline is recorded so a short follow-up does not silently resurrect the offer. Repeating a send instruction after submission can return the existing receipt rather than create another task. [task_key](../../app/fast_agent/consultation.py#L234) hashes the person and question packet, including document/related-question/subject anchors; it does not hash the wording of “yes”.

[attach_choices](../../app/fast_agent/consultation.py#L309) constructs contact choices from retrieved, source-owned evidence. A choice includes the person, document, evidence IDs and bound question ID. The organization overview cannot serve as a generic excuse to route every question to one supervisor. A single clearly documented contact can be selected without another model call. When a model chooses, it selects among these fixed candidates; it cannot supply an arbitrary person or rewrite the question.

Availability is checked separately. A relevant but unavailable supervisor does not cause the engine to substitute an unrelated available person. [Engine.validate](../../app/fast_agent/engine.py#L787) checks the selected action, permission, person, document and evidence together. [Engine.finalize](../../app/fast_agent/engine.py#L921) then creates/reuses the offer or submission record. The engine's submission is a logical request receipt; physical delivery belongs to the controller and mission.

## Retrieval and answer generation

An information query is not rejected by an LLM scope classifier before retrieval. `read` searches the corpus, including the current question independently of history hints. `answer` receives the selected passages and a strict response schema. Its schema disables contact actions: answering and choosing a recipient are different paths. See [retrieval internals](knowledge.md#ranking-and-evidence-assembly).

| Response part | Meaning in this implementation |
| --- | --- |
| Source-ID list, normalized to `LAB` | The generated part cites supplied KB passages |
| `GENERAL` | General model knowledge, visibly distinguished from the KB |
| `INFERENCE` | An inference, not a directly quoted lab fact |
| `UNKNOWN` | An unanswered fact |
| `SOCIAL` | Conversational text |
| `UNVERIFIED` | Useful text survived normalization, but its evidence metadata was missing or invalid |

The intended answer style is brief unless detail was requested. [app/fast_agent/prompts.py](../../app/fast_agent/prompts.py) defines those instructions and schemas; [app/fast_agent/parts.py](../../app/fast_agent/parts.py) normalizes response parts. Citation checks establish that identifiers exist and belong to the supplied evidence. They do not prove that a generated claim is entailed by the passage.

Mixed turns need special care. In [Engine.extra_answer](../../app/fast_agent/engine.py#L745), the consultation result is copied and preserved. The additional question is retrieved independently; its source IDs are remapped to `A1`, `A2`, and so on, while consultation evidence keeps its `S` IDs. The informational writer gets no contact choices. An extra-answer failure can degrade that answer while keeping a valid prepared consultation intact.

## Deadlines and interrupted generation

The default engine deadline is 12 seconds for the entire graph execution. Stage limits below are upper bounds within the remaining time; they are not separate allowances that add up. `budget` reserves roughly 0.35 seconds for final assembly.

| Work | Per-call ceiling in the engine | Output budget |
| --- | --- | --- |
| Interpretation | 4 seconds | 100 model tokens |
| Retrieval stage | 4 seconds; retrieval backend also has its own bound | No answer tokens |
| Contact selection | 5 seconds | 32 model tokens |
| Informational answer | Up to 12 seconds, limited by remaining turn time | 280 tokens brief; 430 detailed |

[Model.generate](../../app/fast_agent/model.py#L80) talks to local Ollama with a JSON schema and serialized streaming calls. It rejects tool proposals; there is no tool-execution loop here. Truncated output can yield completed response parts, but a partial action is never salvaged as permission to send. When a completed text response cannot be decoded as the expected JSON, recovery may retain text with degraded status instead of claiming structured success.

A timed-out reader has a bounded drain/recovery path. Late output is diagnostic data, not a second chance to execute an action. The transport can cancel and recover the selected local runner when it cannot settle. It does not automatically retry the same visitor question as a new turn.

`Engine.turn` attempts to finalize the latest intermediate state after a recoverable failure. A previously prepared valid consultation can survive a failure in the extra information answer. If recovery itself fails, the result preserves a copy of the original session and reports unavailability. Inspect `outcome` (`COMPLETE`, `PARTIAL`, `UNAVAILABLE`), `diagnostics`, `degraded`, `warning` and `ready_for_next_turn` together; fluent text alone does not establish success.

## Trace common interactions

These are reading examples of the implemented branches, not transcripts of measured robot runs.

| Situation | Route and state to inspect |
| --- | --- |
| Visitor asks a lab question | `resolve → read → answer → finalize`; inspect query, source IDs and part basis |
| Visitor asks a general definition absent from the KB | Same information path; answer may be labelled `GENERAL`, rather than fabricating a lab citation |
| Visitor asks who can help with a specific issue | Bind the issue, retrieve source-owned contacts, select/offer a documented person |
| Visitor says “yes” to an existing offer | Reuse pending question/person; inspect `permission`, pending request ID and receipt |
| Visitor asks to send a new topic to another person | Do not reuse the old consent; bind current question and validate a new selection |
| Visitor sends a request and asks a separate information question | Contact path, then `extra_answer`; inspect separate `S` and `A` evidence |
| Visitor repeats a submitted request | Inspect duplicate request ID/task key and the existing receipt |

## Change points

| Intended change | Start here | Behavior to preserve |
| --- | --- | --- |
| Answer wording or length | `prompts.py` and response schemas | Evidence labels and action-disabled answer writer |
| Recognize another control expression | `controls.py` and dialogue-control tests | No consent from malformed/conditional/conflicting interpretation |
| Improve reference resolution | `context.py`, interpretation prompt | Original visitor question and explicit document anchors |
| Change expert selection | `consultation.py`, `Engine.contact` | Fixed question, source-owned candidates, separate availability |
| Add a graph branch | `Engine.__init__`, `Turn`, finalization | One deadline, recovery path and controller commit boundary |
| Replace the model/backend | `model.py` | Structured output, token/time bounds and no replay of late actions |

Read the module's tests with these invariants in mind. The first useful debugging boundary is usually the interpreted decision or bound question packet, before changing retrieval thresholds or the final answer prompt.

## Implementation

| File | Responsibility |
| --- | --- |
| [app/fast_agent/engine.py](../../app/fast_agent/engine.py) | Turn, Engine.turn and graph stages |
| [app/fast_agent/prompts.py](../../app/fast_agent/prompts.py) | Structured interpretation and answer instructions |
| [app/fast_agent/controls.py](../../app/fast_agent/controls.py) | Explicit consent, refusal and control-phrase validation |
| [app/fast_agent/context.py](../../app/fast_agent/context.py) | Resolve references against existing session records |
| [app/fast_agent/parts.py](../../app/fast_agent/parts.py) | Response parts and structural evidence checks |
| [app/fast_agent/model.py](../../app/fast_agent/model.py) | Bounded local Ollama transport |

## Inputs, outputs and connections

| Boundary | Contract |
| --- | --- |
| Receives | Visitor utterance and previously delivered session state from the text/audio/robot adapter |
| Calls | Knowledge retrieval and the local model; consultation helpers for recipient/question binding |
| Returns | Proposed response and session update; the calling controller owns playback/commit |

## Use this module

On the installed Jetson, use `bash run.sh chat --available arash --switch-model` from the app directory. This exercises the same engine through the text adapter. Use `bash run.sh chat --model YOUR_LOCAL_TAG` for a prepared local model; the model must support the expected structured responses. See [usage](../usage.md).

## Modify or extend

Change answer wording/style in `prompts.py`. For a new decision, update the interpretation schema, graph branch, normalization and consuming controller together. Preserve original visitor words when resolving a consultation. Check control-only, evidence-backed, unanswered and changed-subject turns. Replacing the model also requires checking deadlines and malformed/interrupted output behavior.

Choose the intended result below. Each linked guide gives the edit order, connected files and acceptance checks.

| Desired change | Follow this path | Step-by-step guide |
| --- | --- | --- |
| Answer length or tone | `prompts.py` → `Engine.answer` → response parts | [Dialogue changes](../development.md#modify-dialogue-behavior) |
| Interpret a new permission phrase | `REFERENCE` schema → `controls.normalize` → finalization | [Consent and routing](../development.md#change-consultation-rules) |
| Add an action with physical effects | Schema/result → bridge operation → controller/flow | [Mission extension](../development.md#add-a-mission-capability) |

## Verify a change

From the repository root, after creating the [development environment](../development.md):

```bash
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_dialogue_controls.py'
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_answer_quality.py'
```

## Diagnose a failure

Inspect the stage, diagnostics and warning fields in the run log. Malformed model output must not grant consent or fabricate a physical action. These tests isolate orchestration with controlled model responses; use live text dialogue to evaluate the model itself.
