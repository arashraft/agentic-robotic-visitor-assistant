# Module reference

Find the part of the system that owns the behavior you want to understand or change. The modules are grouped below by their role in an encounter. Each reference starts with its purpose and connections, then gives the internal design, source entry points, usage, modification guidance and checks.

Use [architecture](architecture.md) to see the whole system. For a specific change, open the relevant module and use its Design, Use, Modify or Verify links in the interactive guide. The source entry is a starting point; the implementation table identifies the supporting files.

## Conversation and human help

Follow a spoken question from interpretation to evidence, a consultation request and acknowledged speech.

| Module | Responsibility | Source entry |
| --- | --- | --- |
| [Dialogue engine](modules/dialogue.md) | Interpret a visitor turn, retrieve evidence and propose a response. | [engine.py](../app/fast_agent/engine.py) |
| [Knowledge and retrieval](modules/knowledge.md) | Turn reviewed Markdown into citable evidence for the current question. | [knowledge.py](../app/fast_agent/knowledge.py) |
| [Supervisor consultation](modules/consultation.md) | Bind the visitor question, recipient, consent and delivery state. | [consultation.py](../app/fast_agent/consultation.py) |
| [Speech and audio](modules/audio.md) | Capture speech, transcribe, synthesize and track what was played. | [controller.py](../app/audio_agent/controller.py) |

## People and the encounter

Follow a request for attention through person association, enrollment and the physical mission.

| Module | Responsibility | Source entry |
| --- | --- | --- |
| [Robot mission](modules/mission.md) | Coordinate encounters, conversation, supervisor visits and return to the visitor. | [robot_main.py](../app/robot_main.py) |
| [Gesture requests](modules/gestures.md) | Associate a palm or wave with a live body track before admitting a request. | [requests.py](../native/visitor_assistant_demo/requests.py) |
| [People and identity](modules/perception.md) | Produce body/face embeddings and match compatible enrolled identities. | [embedding_worker.py](../native/src/go1_navigation/scripts/embedding_worker.py) |
| [Enrollment and roster](modules/enrollment.md) | Associate a configured supervisor with an appearance record and run availability. | [enroll.py](../native/supervisor_enrollment/enroll.py) |

## Movement and runtime

Follow goals and commands, then the processes and stored records that keep the system running.

| Module | Responsibility | Source entry |
| --- | --- | --- |
| [Navigation and following](modules/navigation.md) | Transform camera observations into bounded goals and controlled movement. | [people_mission.py](../native/src/go1_navigation/scripts/people_mission.py) |
| [Driver and motion guards](modules/driver.md) | Apply lease, freshness, telemetry and posture checks at the motor boundary. | [go1_driver.cpp](../native/src/go1_navigation/src/go1_driver.cpp) |
| [Launch and worker processes](modules/workers.md) | Start the required environments and correlate worker requests with responses. | [client.py](../app/robot_agent/client.py) |
| [State and diagnostics](modules/state.md) | Persist conversation delivery, identity records and per-run diagnostics. | [storage.py](../native/visitor_assistant_demo/storage.py) |
| [Installation tooling](modules/setup.md) | Stage source, prepare assets and verify the deployed environment. | [setup.py](../scripts/setup.py) |

## Plan a modification

Use the [change finder](development.md#common-changes) when you know the result you want but not which module owns it. Each module’s Modify section links directly to the relevant edit path. The guides identify dependencies between files, concrete test commands and the expected outcome.

## Find a supporting file

Use the [file reference](file-reference.md) for owned runtime/support source. The offline HTML has a full-source browser searchable by path, symbol and content. Tests remain beside their subsystems; third-party hand-model helpers retain their notices under `native/visitor_assistant_demo/vendor`.

## Connection map

| You are changing | Read the connected module too |
| --- | --- |
| Dialogue answer or consultation action | Knowledge, consultation, speech controller |
| Identity or gesture association | Enrollment, physical mission |
| Mission transition or delivery acknowledgement | Worker bridge, audio, navigation |
| Goal, transform or velocity behavior | Navigation, driver and target build tooling |
| Persistent schema or model signature | State, enrollment, perception |
