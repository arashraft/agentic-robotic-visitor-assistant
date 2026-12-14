# Enrollment and roster

Enrollment connects a configured supervisor to an appearance record the robot can recognize. It guides capture and confirmation, then saves the binding used when the mission needs to find that person in the room.

Keep three facts separate: the supervisor exists in configuration, their appearance has been enrolled, and they are available for this run. [Consultation](consultation.md) needs all relevant eligibility checks, while [perception](perception.md) needs a gallery compatible with its current model. Adding a name to the knowledge base does not complete enrollment.

[Architecture](../architecture.md) · [All modules](../modules.md) · [Development](../development.md)

## What is being enrolled

Enrollment joins a configured supervisor ID to a gallery appearance record made with a particular recognition model. The configured name, persistent appearance binding and current-run availability remain separate. `init-roster` creates configured names; it does not produce body embeddings or make anyone available.

## Capture and commit transaction

| Step | Owner | What must remain consistent |
| --- | --- | --- |
| Resolve a configured name | `propose_name`, `Roster` | The intended supervisor ID and unambiguous name choice |
| Collect guided poses | Capture adapter and `Continuity` | One continuous participant across all captures |
| Form association | `association` | Compatible model space and distinct pose vectors |
| Final readback/confirmation | Enrollment driver | Explicit confirmation of the selected identity |
| Commit | `commit`, `FileTransaction` | Gallery record, label, roster binding and session files |
| Expose to robot | `supervisor_rows` | Valid persistent binding plus fresh run availability |

[Continuity](../../native/supervisor_enrollment/core.py#L248) checks participant continuity; it is not facial identity authentication. [association](../../native/supervisor_enrollment/core.py#L326) preserves per-pose vectors instead of averaging opposite poses. The enrollment metadata records that pose orientation is not independently verified.

[commit](../../native/supervisor_enrollment/core.py#L419) requires `confirmed is True`, reloads the roster, and rejects a changed roster fingerprint. It begins a recoverable transaction across the gallery file, labels, bindings and session file. An unfinished transaction must be resolved before starting a new enrollment. The transaction mechanism exists because atomic replacement of one JSON file alone cannot keep several related files consistent.

Commit also marks the supervisor available in the current enrollment run. The integrated launcher subsequently writes its explicit run-availability selection; enrollment does not grant availability in every future run.

An explicitly confirmed re-capture replaces both template banks. If the new capture is body-only, an old face is not silently retained. The record creation marker changes, so an in-flight robot selection tied to the old record cannot claim the new record as the same observation.

## Availability and consultation

The mission's roster join checks configured identity, enrollment/gallery compatibility and current-run availability. A visible enrolled person can still be unavailable. A KB expert profile can exist without a physically eligible enrolled supervisor. Contact selection establishes relevance; the roster/bridge establish whether the selected human can be approached for this run.

For enrollment UX changes, keep final confirmation and the roster fingerprint check next to commit. For recognition changes, treat model incompatibility as re-enrollment work. For availability changes, follow the run/session freshness checks rather than writing a permanent availability flag into the gallery.

## Implementation

| File | Responsibility |
| --- | --- |
| [native/supervisor_enrollment/enroll.py](../../native/supervisor_enrollment/enroll.py) | Guide capture and confirmation |
| [native/supervisor_enrollment/core.py](../../native/supervisor_enrollment/core.py) | Roster, Continuity, FileTransaction and commit |
| [native/supervisor_enrollment/capture_ros.py](../../native/supervisor_enrollment/capture_ros.py) | Stopped capture samples and association |
| [native/supervisor_enrollment/voice_client.py](../../native/supervisor_enrollment/voice_client.py) | Spoken enrollment prompts |
| [native/visitor_assistant_demo/roster.py](../../native/visitor_assistant_demo/roster.py) | Join names, model/gallery bindings and availability |
| [native/visitor_assistant_demo/cli.py](../../native/visitor_assistant_demo/cli.py) | init-roster, roster, availability and session commands |

## Inputs, outputs and connections

| Boundary | Contract |
| --- | --- |
| Receives | Configured supervisor identity, camera observations and explicit spoken confirmation |
| Persists | Confirmed name-to-gallery binding and model identity |
| Supplies | Eligible supervisor rows to the mission; availability is selected separately per run |

## Use this module

Follow [supervisor enrollment](../usage.md#enroll-the-supervisor-first). Initialize names, run guided capture and confirm the readback, then inspect `roster`. Start the main mission with the intended `-AvailableSupervisors` choice. Initialization by itself creates names, not recognition samples.

## Modify or extend

For aliases, update the configured name sources and test ambiguity/normalization. For a new supervisor ID, follow [development](../development.md#add-a-supervisor): CLI choices, contact profiles and runtime parsing must agree. Preserve confirmation, capture continuity and atomic association when changing enrollment UX.

Choose the intended result below. Each linked guide gives the edit order, connected files and acceptance checks.

| Desired change | Follow this path | Step-by-step guide |
| --- | --- | --- |
| Add a supervisor or revise availability | Names/contacts → launchers/parsers → capture and run selection | [Supervisor integration](../development.md#add-a-supervisor) |
| Enroll with a different recognition model | Model signature → target checks → compatible gallery | [Model replacement](../development.md#replace-an-identity-model) |

## Verify a change

From the repository root, after creating the [development environment](../development.md):

```bash
PYTHONPATH=native .venv/bin/python -m unittest discover -s native/supervisor_enrollment/tests
.venv/bin/python -m unittest discover -s tests -p 'test_runtime_contracts.py'
```

## Diagnose a failure

Inspect `binding_status` for missing enrollment/gallery or changed model. Do not create gallery records by hand to clear a hold. Physical capture quality still requires the target camera.
