# Robot mission

The mission holds the physical interaction together. It selects the visitor to approach, runs the conversation, visits the chosen supervisor when authorized, and returns to the original visitor. It also decides how to wait or recover when a person or worker is temporarily unavailable.

The mission connects [gestures](gestures.md), [identity](perception.md), [dialogue](dialogue.md) and [navigation](navigation.md). Read it when changing the sequence of an encounter. Keep two questions distinct: which conversation step is committed, and which physical step the robot is currently carrying out.

[Architecture](../architecture.md) · [All modules](../modules.md) · [Development](../development.md)

## The mission has two related state machines

The conversation controller tracks the exchange (`VISITOR`, staff reply/confirmation, return delivery). The physical flow tracks reaching and keeping the right person, waiting for an asynchronous job and recovering from loss. A physical `RETURN` stage and a conversation `WAIT_VISITOR` phase describe different responsibilities.

| Layer | What it adds | Start reading |
| --- | --- | --- |
| `ContinuousConsole` | Goal lifecycle, planner/controller action work and motion holds | [ContinuousConsole](../../native/src/go1_navigation/scripts/continuous_goal.py#L23) |
| `HumanFollower` | Target observations, person paths, repositioning and following control | [HumanFollower](../../native/src/go1_navigation/scripts/human_follow.py#L48) |
| `PeopleMission` | Recognition, person-directed search and embedding interface | [PeopleMission](../../native/src/go1_navigation/scripts/people_mission.py#L31) |
| `RobotMission` | Gesture admission, visitor encounters and worker jobs | [RobotMission](../../native/visitor_assistant_demo/robot_mission.py#L71) |
| `VisitorFlow` | Asynchronous dialogue/staff/return stages | [VisitorFlow](../../native/visitor_assistant_demo/robot_flow.py#L10) |
| `ClassicFlow` | Presence observation, loss windows and retirement/draining behavior | [ClassicFlow](../../app/robot_agent/presence.py#L96) |
| `FastFlow` | Explicit playback acknowledgement before normal flow advancement | [FastFlow](../../app/robot_agent/flow.py#L6) |
| `Bridge` | Session/task/physical checks around the dialogue controller | [Bridge](../../app/robot_agent/service.py#L48) |

The names reflect the inheritance/adaptation layers present in this source tree. They are not a set of interchangeable launch versions. Read from `FastFlow` toward its base flow when tracing an overridden completion event.

## One outstanding job

`VisitorFlow` keeps a single future/job, a stage, an `after` destination, an epoch and the current session/task. A new job cannot overwrite an outstanding one. This makes a completed result attributable to the operation that requested it while the ROS tick continues independently.

```mermaid
flowchart TD
    T[Mission tick] -->|No active job| S[Submit worker job]
    S --> P[Wait for completion]
    P -->|Current encounter| C[Handle result]
    P -->|Retired encounter| D[Drain and discard]
    C -->|Spoken output| A[Play and acknowledge]
    C -->|No speech pending| N[Advance stage]
    A -->|Committed delivery| N
    A -->|Incomplete delivery| P
```

Departure/cancellation can invalidate the encounter while a model or audio call is still running. The flow increments its epoch, cancels audio where appropriate, clears physical references and drains the old future. Its eventual result must not attach to the next visitor. Retirement also verifies the session being ended. Resuming search is a separate guarded physical decision, not a side effect of receiving late text.

## Gesture admission to encounter binding

`RobotMission` combines `RequestGate` with a request-specific target lock. While waiting for a hand request, an arbitrary nearby person cannot become the approach target. Once a request is admitted, its selected track, capture time, ownership episode and navigation revision stay attached to the encounter.

`record_encounter` stores gallery identity, track, appearance epoch, model key, record creation marker and navigation revision. Gesture encounters also carry the owner epoch/capture timestamp. Validity checks compare these bindings against current observations. Reusing a numeric camera track ID is not sufficient to preserve an encounter.

People outside the navigable room still participate in image ownership checks. They can make a crop or hand ambiguous even though the robot is not allowed to approach them. See [gesture ownership](gestures.md#ownership-before-admission) and [identity association](perception.md#capture-association-before-recognition).

## Speech acknowledgement and physical identity

[Bridge.response](../../app/robot_agent/service.py#L102) can project the phase that will follow queued speech. This helps the physical flow plan what comes next; it does not commit that phase. The outbox still contains the proposed session until delivery is acknowledged.

| Operation | Checks and effect |
| --- | --- |
| `Bridge.route` | Validate the current speaker/session. If output is pending, return saved output instead of generating again |
| `Bridge.say` | Check the expected target proof, play the saved remainder, record successful playback with outbox ID, physical key and monotonic time |
| `Bridge.acknowledge` | Require fresh proof and the matching successful playback; then call controller playback/commit |
| `FastFlow.completed` | After `robot_say`, request `playback_ack`; advance the base flow only when acknowledgement succeeds |

The acknowledgement path rejects stale or mismatched playback. A playback record older than three seconds at acknowledgement requests replay instead of committing it to a newly checked audience. An unsuccessful speech result must not fall through to a generic “job finished” transition.

## Presence and loss windows

`ClassicFlow` distinguishes `PRESENT`, positive absence/loss observations and `UNKNOWN`. Missing/stale/duplicated data is not proof that a person departed. Its loss window requires fresh evidence over both camera time and monotonic time, with a bounded gap between samples. In this source, frames must be fresh within 0.45 seconds; confirmed loss requires five seconds of evidence, maximum gap 0.75 seconds, and stable return uses 0.20 seconds.

Repeated, missing or out-of-order frames cannot advance the loss timer. This matters when inference pauses or DDS delivery stalls: elapsed wall time alone should not retire an interaction. Staff loss during audio has its own drain/unavailability handling before visitor return.

## Change the mission without mixing responsibilities

Add a new conversational operation at the bridge/controller boundary; add a new physical stage in the flow with explicit entry, job completion, cancellation and loss behavior. A new perception result must carry capture identity through the caller and receiver. Movement changes belong in following/navigation rather than a dialogue callback. For any new asynchronous branch, trace what happens if departure occurs just before completion and just before speech acknowledgement.

## Implementation

| File | Responsibility |
| --- | --- |
| [app/robot_main.py](../../app/robot_main.py) | ROS-integrated application entry point |
| [app/robot_agent/flow.py](../../app/robot_agent/flow.py) | FastFlow integration and delivery transitions |
| [app/robot_agent/presence.py](../../app/robot_agent/presence.py) | Presence-sensitive flow adapter |
| [app/robot_agent/service.py](../../app/robot_agent/service.py) | Bridge and RobotController |
| [native/visitor_assistant_demo/robot_flow.py](../../native/visitor_assistant_demo/robot_flow.py) | VisitorFlow physical interaction base |
| [native/visitor_assistant_demo/robot_mission.py](../../native/visitor_assistant_demo/robot_mission.py) | RobotMission extending PeopleMission |

## Inputs, outputs and connections

| Boundary | Contract |
| --- | --- |
| Receives | Bound gestures, identity/proof observations, speech/worker results |
| Calls | Dialogue bridge plus the native mission/navigation port |
| Produces | Encounter transitions, navigation goals and acknowledged conversation delivery |

## Use this module

Use the full moving command in [usage](../usage.md#moving-visitor-assistant-run), after enrollment and readiness. For code inspection, read `robot_main.py`, then the flow/bridge, then the native base. The mission is integrated with ROS and workers; do not instantiate it as a standalone text engine.

## Modify or extend

Add an encounter step in the flow and define the corresponding bridge/mission operation. Keep blocking ASR/LLM work in futures/workers. Specify how target loss, a changed track, interrupted playback and retry affect the step. Preserve before/after-delivery identity checks and request IDs. Reuse native goals and lease handling when adding movement.

Choose the intended result below. Each linked guide gives the edit order, connected files and acceptance checks.

| Desired change | Follow this path | Step-by-step guide |
| --- | --- | --- |
| Add an encounter step | Bridge operation → asynchronous flow → mission port | [Mission extension](../development.md#add-a-mission-capability) |
| Add a tool or a status operation | Caller → worker dispatcher → result handling | [Worked code extension](../development.md#add-a-worker-operation) |
| Change following or goal behavior | Launch distance or native geometry/goal code | [Navigation changes](../development.md#change-navigation-and-following) |

## Verify a change

From the repository root, after creating the [development environment](../development.md):

```bash
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_robot_bridge.py'
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_robot_presence.py'
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_robot_delivery_context.py'
```

## Diagnose a failure

A stale proof, lost visitor and missing playback receipt are different failure causes. Check bridge/flow events before modifying navigation. Visual identity binding does not authenticate the acoustic speaker.
