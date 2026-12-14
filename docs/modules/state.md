# State and diagnostics

State records let an interaction survive longer than a single model call or camera frame. This module separates reviewed knowledge, conversation progress, pending speech, identity records and diagnostics according to who owns them and how long they remain valid.

Use this page when adding a persistent field, inspecting a saved session or changing restart behavior. [Audio](audio.md) owns delivered conversation state; [enrollment](enrollment.md) owns supervisor bindings; [perception](perception.md) checks model compatibility. Recovering a file does not by itself restore a valid physical encounter.

[Architecture](../architecture.md) · [All modules](../modules.md) · [Development](../development.md)

## State ownership and lifetime

| Data | Owner | Recovery or regeneration |
| --- | --- | --- |
| Reviewed KB and contacts | Maintainer/source tree | Versioned source; validate before indexing |
| Passage vectors | Retrieval worker | Rebuild from matching corpus and encoder signatures |
| Conversation session | Dialogue controller | Resume from persisted session after role checks |
| Outbox | Dialogue controller | Resume saved remaining speech; commit only the matching delivery |
| Physical visitor/task binding | Robot bridge/mission | Revalidate target/session/task before use |
| Enrollment and gallery | Enrollment/recognition components | Persistent model-specific records; explicit re-capture/migration |
| Availability | Run roster | Fresh run-scoped selection, independent of enrollment |
| Diagnostic logs | Each runtime component | Evidence for debugging; not executable resume state |

The engine proposes a copied session. `Controller.save` stores controller/session/outbox state. `Bridge.persist` adds physical exchange state. Enrollment uses a multi-file transaction because its gallery and roster records must agree. These mechanisms solve different persistence problems; an atomic JSON write is not a global transaction across all components.

## Identity fields are not interchangeable

A track ID identifies a camera observation stream that may be reused. A gallery person identifies an appearance record. A supervisor ID identifies a configured contact. A session ID identifies a conversation; a task ID identifies one consultation; an outbox ID identifies one saved speech delivery. Model key and record creation marker identify the recognition space and record generation. Keep these fields explicit in any new stored object or protocol.

A response cannot be marked delivered just because its text appears in a model log. Follow the outbox ID through successful playback and acknowledgement, then inspect the resulting controller commit. Likewise, a confirmed supervisor instruction is evidence of that exchange; it is not automatically an approved permanent lab fact.

## Resume and schema changes

`resume_role_check` pauses the audio controller and reconstructs the appropriate arrival stage. The robot bridge then checks the physical audience rather than trusting the last saved pose. Derived indexes may be regenerated; a gallery binding cannot be regenerated from a display name. For a new persisted field, define the default/migration behavior for old files and the validation behavior for inconsistent session/task/record identities.

When reconstructing a fault, collect the interpreted decision, bound question, retrieval routes, outbox events, worker request IDs and physical/motion status around the same interval. Avoid treating a late worker completion from a retired epoch as the state of the current visitor.

## Implementation

| File | Responsibility |
| --- | --- |
| [native/visitor_assistant_demo/storage.py](../../native/visitor_assistant_demo/storage.py) | Atomic JSON and shared persistence helpers |
| [native/visitor_assistant_demo/visitor_names.py](../../native/visitor_assistant_demo/visitor_names.py) | Confirmed visitor-name bindings |
| [app/robot_agent/service.py](../../app/robot_agent/service.py) | Bridge.persist and physical session state |
| [app/audio_agent/controller.py](../../app/audio_agent/controller.py) | Controller.save, pending speech and request state |
| [app/robot_agent/solo.py](../../app/robot_agent/solo.py) | Private per-run role-test identity copy |
| [app/fast_agent/logging.py](../../app/fast_agent/logging.py) | Dialogue diagnostic artifacts |
| [app/collect_robot.py](../../app/collect_robot.py) | Collect current-run diagnostics |

## Inputs, outputs and connections

| Boundary | Contract |
| --- | --- |
| Receives | Confirmed state changes and runtime diagnostic events |
| Persists | Session/request/outbox JSON and identity-related records under component runtime roots |
| Supplies | Recovery state and inspectable logs; no automatic promotion into the KB |

## Use this module

Use `/status` in stationary audio and the per-run logs for conversation state. For a current robot archive, run `bash run.sh collect` from the installed app. See [configuration](../configuration.md#persistent-and-derived-data) for the state categories. Archives can include conversation text and identifiers even when raw audio/vectors are excluded.

## Modify or extend

When adding persisted fields, update validation, serialization and resume behavior together. Test incomplete/old/missing data and session/task mismatches. Keep derived caches tied to source/model identities. A schema change that invalidates galleries or deployment state needs an explicit migration/re-enrollment plan; do not silently reinterpret existing records.

Choose the intended result below. Each linked guide gives the edit order, connected files and acceptance checks.

| Desired change | Follow this path | Step-by-step guide |
| --- | --- | --- |
| Add a durable field or schema version | Owning constructor → validator → save/load → consumers | [State changes](../development.md#change-persisted-state) |
| Change what makes two requests the same | Question packet → `task_key` → stored request and outbox | [Request identity](../development.md#change-consultation-rules) |

## Verify a change

From the repository root, after creating the [development environment](../development.md):

```bash
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_solo_identity.py'
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_robot_delivery_context.py'
```

## Diagnose a failure

A generated response in a log is not a delivery receipt. A confirmed supervisor response is not permanent knowledge. Inspect outbox/acknowledgement and the bound session when reconstructing an interrupted interaction.
