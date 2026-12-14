# Project architecture

The system is designed around a visitor interaction that may span several locations: encounter the visitor, answer locally or obtain a supervisor response, and deliver it to the same visitor. Language, identity and movement have different latency and failure modes, so the implementation gives each a separate owner.

## Read the design in three layers

At the conversation layer, the robot determines what was asked and prepares a response or a bound supervisor request. At the interaction layer, it keeps that exchange attached to the right people and waits for delivery. At the movement layer, it reaches the selected target through navigation and independent motion checks.

These layers explain a distinction that appears throughout the code: **deciding what should happen is separate from recording that it happened**. An answer can be ready before it is spoken; a consultation can be authorized before the supervisor hears it; a goal can exist before movement is permitted.

The functional diagram shows responsibility. The process diagram shows where code runs. Use the boundary tables to follow the data between them, then open a module for its internal decisions and state.

## Dialogue engine architecture

Open [Dialogue architecture](dialogue-architecture.md) for the conversation subsystem’s six-node turn graph, component map, retrieval pipeline and state/delivery boundaries. It has its own entry in the main navigation. The [dialogue module](modules/dialogue.md#internal-architecture) provides the deeper stage-by-stage implementation and modification details.

## Functional architecture

```mermaid
flowchart TD
    O[Operator console] --> M[Robot mission]
    P[People and gestures] --> M
    E[Enrollment and availability] --> M
    M --> D[Dialogue and consultation]
    D --> K[Knowledge retrieval]
    D --> A[Speech and playback]
    M --> N[Navigation and following]
    N --> G[Guarded Go1 driver]
```

| Boundary | Information passed | Owner after the handoff |
| --- | --- | --- |
| Camera → perception | Image, camera geometry, tracks and capture time | Identity/gesture workers validate association |
| Gesture/identity → mission | Bound request, target observation, stopped gallery proof | Mission selects the next encounter step |
| Mission → dialogue bridge | Utterance, physical proof, session/task identifiers | Bridge validates the encounter and calls the dialogue controller |
| Engine → controller | Proposed text, updated session and consultation decision | Controller queues speech and tracks delivery |
| Controller → audio | Listen/speak operation and saved speech remainder | Audio worker returns transcript or playback result |
| Mission → navigation | Target/goal and requested motion profile | Native navigation and lease checks own movement |
| Navigation → driver | Bounded, fresh velocity command | C++ driver checks motor-command prerequisites |

A track ID, an enrolled identity, a configured supervisor and an available contact are distinct records. The roster joins the relevant records; neither a visible face nor a KB profile alone makes a person eligible for consultation.

## Process architecture

```mermaid
flowchart TD
    C[PowerShell console] --> R[ROS mission process]
    R --> D[Dialogue worker]
    R --> V[Gesture worker]
    D --> S[Speech worker]
    D --> T[Text retrieval worker]
    R --> N[Native ROS service]
    I[Identity worker] --> N
    D --> L[Local Ollama service]
```

| Process | Entry point | Python/runtime | Connection |
| --- | --- | --- | --- |
| Robot mission | `app/robot_main.py` | System Python with ROS overlay | ROS callbacks plus asynchronous worker calls |
| Dialogue bridge | `app/robot_worker.py` | Dialogue virtual environment | JSON lines over subprocess pipes |
| Gesture inference | `app/vision_worker.py` | Audio/inference environment | Separate resident JSON worker |
| Speech | `app/tools/audio_worker.py` | Audio environment | Cancellable request/response transport |
| Text retrieval | `app/tools/text_worker.py` | Audio/inference environment | Encoder/reranker requests |
| Person embeddings | `embedding_worker.py` | People environment with system GPU/ROS libraries | ROS image and embedding interfaces |
| Navigation/driver | `go1_nav_service.py`, ROS launch and C++ nodes | System ROS environment and compiled binaries | ROS topics/services and Unitree SDK |
| Language model | Local Ollama | Separate local service | HTTP on `127.0.0.1:11434` |

The PowerShell launcher delegates to `app/robot_remote.sh`. That script checks integration, starts the native service, selects run availability, starts the identity worker and launches the mission. `MissionClient` creates the dialogue and gesture workers; the dialogue stack creates its speech and retrieval clients as needed.

Slow ASR/model work runs outside the navigation tick. `ResidentClient` admits one outstanding operation per worker and matches `request_id`. An unknown result after timeout closes the worker process group; a matched completed audio error can be recovered without restarting it. See [worker transport](modules/workers.md).

## Internal designs

Start with the two system diagrams above, then open the module for the decision or state you want to trace. Each module explains its internal branches, records, failure handling and modification points. In the offline guide, selecting a diagram component opens its explanation and implementation; function links jump to the corresponding source line.

| Design question | Detailed reference | Main code |
| --- | --- | --- |
| How does an utterance become an answer or supervisor request? | [Dialogue graph, intent and reference binding](modules/dialogue.md#internal-architecture) | `app/fast_agent/engine.py`, `controls.py`, `context.py` |
| How are evidence and expert candidates selected? | [Ranking, evidence budgets and index identity](modules/knowledge.md#ranking-and-evidence-assembly) | `app/fast_agent/knowledge.py`, `retrieval.py`, `app/tools/text_worker.py` |
| How does the question stay attached to the right supervisor? | [Request records and consultation phases](modules/consultation.md#request-record) | `app/fast_agent/consultation.py`, `app/audio_agent/controller.py` |
| When is a spoken response considered delivered? | [Outbox and commit rules](modules/audio.md#delivery-is-a-transaction) | `Controller.queue`, `Controller.playback`, `Bridge.acknowledge` |
| How do conversation and movement stay synchronized? | [Mission layers, jobs and loss windows](modules/mission.md#the-mission-has-two-related-state-machines) | `FastFlow`, `ClassicFlow`, `VisitorFlow`, `RobotMission` |
| How are hands, bodies, faces and people associated? | [Gesture ownership](modules/gestures.md#ownership-before-admission), [capture and gallery comparison](modules/perception.md#capture-association-before-recognition) | Gesture binding, embedding worker and recognition gallery |
| What does enrollment persist? | [Capture/commit transaction](modules/enrollment.md#capture-and-commit-transaction) | `native/supervisor_enrollment/core.py` |
| What allows a navigation command to move the robot? | [Navigation command path](modules/navigation.md#velocity-path-and-permission), [final gates](modules/driver.md#command-path-and-final-gates) | Following, live world, lease bridge and C++ driver |
| What happens after a timeout or restart? | [Worker lifecycle](modules/workers.md#resident-request-lifecycle), [state lifetimes](modules/state.md#state-ownership-and-lifetime) | Resident clients, controller persistence and physical revalidation |

## One complete supervisor interaction

1. A palm/wave is bound to a continuous body-track episode. The mission admits that visitor request and approaches through the native navigator.
2. A fresh stopped gallery proof binds the conversation to the observed person. Speech is transcribed; `Engine.turn` resolves the utterance and searches the reviewed corpus when required.
3. If the KB can answer, the engine returns evidence-backed response data. If consultation is appropriate, the request packet preserves the visitor's question, chosen contact and authorization. A new subject cannot inherit consent for an unrelated request.
4. The controller queues the response. Playback and a fresh physical proof acknowledge delivery before the physical flow advances.
5. The mission selects an eligible enrolled supervisor and uses navigation to find/approach that person. The supervisor hears the bound question, supplies a response and confirms the readback.
6. The mission reacquires the visitor. The bridge checks the visitor/session/task binding again, speaks the saved response and commits its delivery once.

The actual policy is distributed across [consultation](modules/consultation.md), [mission](modules/mission.md) and [audio](modules/audio.md). These steps describe the intended control flow, not a claim of measured end-to-end success.

## Why these boundaries exist

| Design choice | Purpose in this project | Main implementation |
| --- | --- | --- |
| Proposed turn separate from delivered state | Interrupted speech must not be recorded as fully heard | `Engine.turn`, `Controller.queue`, `Controller.playback` |
| Explicit question/recipient/consent binding | Prevent topic mixing and repeated supervisor requests | `consultation.py`, `controls.py`, `state.py` |
| Physical proof around speech delivery | Reject stale or wrong-person handoff context | `Bridge.route`, `Bridge.acknowledge` |
| Process-specific environments | Keep ROS, ASR, retrieval and GPU library requirements isolated | `MissionClient`, `ResidentClient`, environment scripts |
| Derived text indexes | Preserve Markdown as the reviewed source of knowledge | `Corpus`, `Knowledge`, `text_worker.py` |
| Model-specific identity galleries | Prevent reuse of incompatible appearance vectors | `recognition_profile.py`, `recognition_gallery.py` |
| Native motion checks | Keep heartbeat and command validity independent of LLM response time | `lease_bridge.py`, `runtime_link.py`, `go1_driver.cpp` |

These boundaries constrain orchestration; they do not make speech recognition, visual recognition or generated factual claims infallible. There is no acoustic speaker verification in the supervisor exchange: the physical visual binding is separate from who produced an audible voice.

## ROS interfaces to inspect

Names below are relative to the namespace `/go1_nav5/`, defined in `nav_common.py`. The namespace is an interface identifier used by the running components.

| Interface | Type | Connection |
| --- | --- | --- |
| `embedding_request` | `std_msgs/String` | People mission → embedding worker |
| `embedding_result`, `embedding_status` | `std_msgs/String` | Embedding worker → mission |
| `embedding_enable` | `std_srvs/SetBool` | Mission → embedding worker service |
| `people_control` | `rcl_interfaces/SetParametersAtomically` | Control caller → people mission |
| `people_directory` | `std_srvs/Trigger` | Directory caller → people mission |
| `people_status`, `visitor_status` | `std_msgs/String` | Mission state for operators/other components |
| `people_motion_profile` | `std_msgs/String` | Mission → lease bridge |
| `operator_heartbeat` | `std_msgs/Header` | Operator link → lease bridge |
| `cmd_vel_planned`, `cmd_vel_smoothed`, `cmd_vel_checked` | `geometry_msgs/Twist` | Navigation stages → lease checks |
| `cmd_vel_profiled` | `geometry_msgs/TwistStamped` | Profiled command from lease bridge |
| `arm`, `stop`, `resume_operator_link` | `std_srvs/Trigger` | Runtime control services on lease bridge |
| `recover_motion` | `rcl_interfaces/SetParametersAtomically` | Mission recovery → lease bridge |

The JSON carried by `String` messages is defined at the publishing/receiving code, not by a separate generated ROS message package. Read both endpoints before changing a field. Camera and odometry topics are configured separately in [navigation.yaml](../native/src/go1_navigation/config/navigation.yaml).

## State and configuration

Reviewed knowledge and model metadata are versioned with source. Conversation/outbox JSON, enrollment bindings, gallery vectors, derived indexes and run logs are runtime data. A supervisor's confirmed answer remains a request/session record until a maintainer deliberately publishes it as reviewed knowledge. See [configuration](configuration.md) and [state](modules/state.md) for locations and lifetimes.

## Trace one response across the boundaries

| Boundary | What crosses it | What has not happened yet |
| --- | --- | --- |
| Mission → bridge | Utterance plus fresh physical proof and session/task identity | The new utterance has not changed committed conversation state |
| Bridge → engine | Utterance and committed session | No new response has been delivered |
| Engine → controller | Proposed response, copied session and optional bound consultation receipt | The proposal is not yet committed |
| Controller → speech worker | Outbox ID and remaining speech | Completion and audience still need acknowledgement |
| Speech → bridge | Matched playback result | The physical proof must still match at acknowledgement |
| Bridge → controller | Accepted acknowledgement for the same outbox/person | Controller can now commit session and next phase |
| Flow → navigation | Next permitted physical stage/target | Navigation and driver still apply their own motion gates |

This trace is the key to reading the integration. `robot_state.phase` in a bridge response can describe the phase after queued speech. The physical flow must still wait for the playback acknowledgement before treating that phase as committed. Similarly, `SUBMITTED` means the visitor authorized a consultation; it does not mean the supervisor has heard the question. Those distinctions are explicit in the [mission](modules/mission.md) and [consultation](modules/consultation.md) references.
