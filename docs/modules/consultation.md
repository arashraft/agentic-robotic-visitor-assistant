# Supervisor consultation

A supervisor consultation is a small, tracked task: carry this visitor’s question to this person, obtain a confirmed reply and deliver it back. This module keeps the question, recipient, permission and receipt together across the conversation.

Read this page when a request is sent to the wrong person, repeated, or attached to an earlier subject. [Dialogue](dialogue.md) prepares the request, [audio](audio.md) manages the question and reply, and the [mission](mission.md) handles reaching the people involved. Each layer records a different part of completion.

[Architecture](../architecture.md) · [All modules](../modules.md) · [Development](../development.md)

## Question selection and physical delivery are separate

There are three connected pieces: the engine binds a question and chooses a documented contact; the audio controller owns the durable request/reply exchange; the robot bridge binds that exchange to an enrolled person in the room. A logical `SUBMITTED` record does not mean the supervisor has heard it.

[bind_resolved_question](../../app/fast_agent/consultation.py#L179) selects the question before contact inference. [attach_choices](../../app/fast_agent/consultation.py#L309) attaches only compatible evidence/contact choices. [Engine.request](../../app/fast_agent/engine.py#L855) creates the record; [Engine.submit](../../app/fast_agent/engine.py#L902) records authorization/availability. See the [dialogue binding rules](dialogue.md#how-a-supervisor-request-keeps-its-subject) for the exact current/saved/pending branches.

## Request record

| Field | Purpose |
| --- | --- |
| `id`, `task_key` | Receipt identity and duplicate detection |
| `person`, `name` | Selected configured contact; physical eligibility is checked separately |
| `question`, `visitor_words` | Rendered question packet and the visitor's original words |
| `question_context`, `question_id` | Bound question, subjects, related questions, document anchors and binding origin |
| `documents`, `evidence` | Sources supporting the contact choice |
| `offer_text`, `consent_text` | What was offered and how the visitor authorized it |
| `status`, `delivery_status` | Logical request state and physical/audio progress |
| `reply` and confirmation fields | Human response retained for this consultation |

The task key includes the person and question context, not a vague summary or approval phrase. A valid pending acceptance reuses the stored request. Selecting a different subject or person requires a new valid binding. If the intended question is unresolved, the code asks for a readback confirmation instead of inventing what “ask him” means.

## State transitions

The diagram shows the normal controller path. Its arrows describe completed delivery or an explicitly accepted input, not simply a generated string.

```mermaid
flowchart TD
    V[VISITOR] -->|Visitor receipt played| W[WAIT_SUPERVISOR]
    W -->|Question played to staff| R[STAFF_REPLY]
    R -->|Reply readback played| C[STAFF_CONFIRM]
    C -->|Correction readback| C
    C -->|Confirm and play acknowledgement| B[WAIT_VISITOR]
    B -->|Reply played to visitor| V
    V -->|Closing response played| N[WAIT_NEW]
```

| Event | Logical/request effect | Controller consequence |
| --- | --- | --- |
| Engine offers a contact | `OFFERED`, pending request | Stay with visitor; consent is still needed |
| Authorized, available request | Proposed `SUBMITTED` | Queue visitor receipt with proposed session |
| Receipt playback commits | Committed `SUBMITTED` | `WAIT_SUPERVISOR`, active request set |
| Supervisor question playback commits | `QUESTION_PLAYED_TO_SUPERVISOR` | Accept a staff reply |
| Staff gives an answer | Save draft, queue readback | Wait for confirmation after readback |
| Staff confirms | `RECEIVED`, `REPLY_CONFIRMED` | Queue acknowledgement, then `WAIT_VISITOR` |
| Visitor reply playback commits | `DELIVERED`, `REPLY_PLAYED_TO_VISITOR` | Clear active request/draft and resume visitor dialogue |

`REPLACE` and `APPEND` edit the draft and cause another readback. `CANCEL` cancels the consultation. An unrecognized confirmation does not mark the draft confirmed. These branches live in [Controller.staff_confirmation](../../app/audio_agent/controller.py#L232). A human answer remains a session/request result, not an automatically approved KB update.

## Who is allowed to receive the exchange

[Bridge.command](../../app/robot_agent/service.py#L320) checks the saved session/task before entering a supervisor or visitor stage. For a supervisor it checks the selected enrolled person, model key, record generation and present availability. For the returning visitor it checks the original physical identity. If the selected supervisor is no longer eligible, the bridge reports unavailability; it does not silently appoint another person.

Stationary audio uses an operator-asserted speaker role. Robot operation adds visual target binding. Neither path performs acoustic speaker verification: someone else's voice can be audible near the visually selected person. The controller records `acoustic_verified: false` on delivered replies so the record does not imply a voice-authentication result.

## Cancellation and restart

A pending outbox prevents another generation from replacing unsaid text. Cancellation can remove a proposed handoff before its session is committed. Departure clears delivery work and moves the controller to a new-visitor wait. On resume, `resume_role_check` pauses operation and re-establishes who should be addressed: confirmed replies return to visitor delivery; interrupted staff stages return to supervisor arrival checks. It does not assume that the current microphone audience is the previous audience.

For routing changes, inspect the bound packet and candidate evidence before the controller. For repeated prompts, inspect pending/request IDs and outbox commit events. For a correct answer delivered to the wrong stage, inspect physical proof, phase projection and playback acknowledgement together.

## Implementation

| File | Responsibility |
| --- | --- |
| [app/fast_agent/consultation.py](../../app/fast_agent/consultation.py) | packet, bind_resolved_question, checked_selection, send_allowed, task_key |
| [app/fast_agent/state.py](../../app/fast_agent/state.py) | Session and consultation records |
| [app/fast_agent/controls.py](../../app/fast_agent/controls.py) | Consent and subject/reference interpretation |
| [app/audio_agent/controller.py](../../app/audio_agent/controller.py) | Outbox and supervisor/visitor phase transitions |
| [app/robot_agent/service.py](../../app/robot_agent/service.py) | Physical binding and delivery acknowledgement |

## Inputs, outputs and connections

| Boundary | Contract |
| --- | --- |
| Receives | Visitor-owned question, evidence/contact candidates and pending session request |
| Connects | Dialogue selection → controller handoff → physical mission |
| Returns | Bound request or offer; confirmed supervisor reply remains associated with its task |

## Use this module

Use the normal text or stationary audio entry point. In stationary audio, `/staff arash` and `/visitor` manually select the role; inspect `/status` before replying. In a robot mission, navigation/identity determine arrival through the bridge. There is no standalone consultation service to launch.

## Modify or extend

To change routing, adjust the documented contact choices and selection logic while preserving the raw visitor question. For new consent wording, change normalization and tests for acceptance, refusal, a new subject and explicit references to an earlier request. Extend request identity/serialization together if adding a field. Never substitute generated answer prose for the question being carried.

Choose the intended result below. Each linked guide gives the edit order, connected files and acceptance checks.

| Desired change | Follow this path | Step-by-step guide |
| --- | --- | --- |
| Change who is selected or what counts as consent | `attach_choices` / `Engine.contact` or `controls.normalize` | [Consultation rules](../development.md#change-consultation-rules) |
| Add a new eligible person | Contact/profile records → launch choices → enrollment | [Supervisor integration](../development.md#add-a-supervisor) |
| Add a field to a request | Request constructor → task identity → serialization/consumers | [State compatibility](../development.md#change-persisted-state) |

## Verify a change

From the repository root, after creating the [development environment](../development.md):

```bash
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_consultation_context.py'
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_request_idempotency.py'
```

## Diagnose a failure

For a wrong-topic or repeated handoff, inspect the original utterance, packet question, recipient, task ID and outbox state together. A successful text simulation does not establish physical supervisor recognition.
