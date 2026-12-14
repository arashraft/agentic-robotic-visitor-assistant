# Gesture requests

A wave or open palm is a request for attention only when it can be associated with a visible person. This module turns camera detections into an interaction request that the mission can evaluate, while handling overlapping people and changing track IDs.

Gesture detection answers “is a hand requesting attention?”; body association answers “whose hand is it?”; request admission decides whether to act now. The [mission](mission.md) consumes the admitted request, while [people and identity](perception.md) handles recognition across the encounter.

[Architecture](../architecture.md) · [All modules](../modules.md) · [Development](../development.md)

## Ownership before admission

There are three decisions: detect a gesture, associate it with a body, then admit that person's interaction request. None supplies a person's name. [TrackEpisodes](../../native/visitor_assistant_demo/gesture_binding.py#L10) tracks continuity beyond a raw numeric track ID; [scene_people](../../native/visitor_assistant_demo/gesture_binding.py#L51) supplies every relevant visible body as a possible hand owner/blocker.

A body outside the navigable area can still overlap a hand in the image. It therefore remains an ownership competitor, even though it cannot be selected for approach. The detector's image scale/crop transform and the capture timestamp must survive worker transport so a returned hand is matched against the correct frame and episode.

## RequestGate policy

[RequestGate.select](../../native/visitor_assistant_demo/requests.py#L15) admits at most one active request. A candidate must be confirmed, in the front region, have a track, carry finite ordered capture times and have its last observation within one second of the camera clock. Its first capture must be later than the last completed event for that track. Among valid batched candidates, the earliest first capture wins, with a stable track-string tie-break.

`finish` clears the active track and retains a bounded completion history. The camera clock/epoch is part of this policy; mixing wall time with camera capture time breaks its freshness and duplicate checks.

## Inference depends on mission purpose

| Physical purpose | Embedding policy |
| --- | --- |
| Wait for a hand request | Idle; do not enroll every visible person |
| Approach/greet/interact with selected visitor | Selected track only; enrollment allowed for the visitor encounter |
| Find supervisor or return visitor | Compare against saved target identity; no new enrollment and no new gesture required |

This policy is in [embedding_policy](../../native/visitor_assistant_demo/requests.py#L54). The mission also checks the request binding against the current lock, owner episode and navigation revision. A valid old gesture result cannot authorize a new encounter after those bindings change.

When adding a gesture, test the complete detection → ownership → admission chain. Include two overlapping people, an out-of-room blocker, a reused track ID and a delayed worker response. A higher detector score cannot resolve an ambiguous owner.

## Implementation

| File | Responsibility |
| --- | --- |
| [native/visitor_assistant_demo/requests.py](../../native/visitor_assistant_demo/requests.py) | Interaction request admission and ordering |
| [native/visitor_assistant_demo/gesture_binding.py](../../native/visitor_assistant_demo/gesture_binding.py) | Associate a hand event with a continuous body episode |
| [native/visitor_assistant_demo/gesture_range.py](../../native/visitor_assistant_demo/gesture_range.py) | Image scaling and native-resolution crops |
| [native/visitor_assistant_demo/gesture_model.py](../../native/visitor_assistant_demo/gesture_model.py) | Palm/hand ONNX inference |
| [native/visitor_assistant_demo/gesture_policy.py](../../native/visitor_assistant_demo/gesture_policy.py) | Gesture decision policy |
| [app/vision_worker.py](../../app/vision_worker.py) | Separate inference process |
| [native/visitor_assistant_demo/stationary_gesture_test.py](../../native/visitor_assistant_demo/stationary_gesture_test.py) | Camera observation entry |

## Inputs, outputs and connections

| Boundary | Contract |
| --- | --- |
| Receives | Captured image, camera geometry, body tracks and capture timestamp |
| Checks | Hand ownership, coordinate scaling and continuous track episode |
| Returns | A bound request event for mission admission, or rejection |

## Use this module

Use the Windows `-Observe` command in [usage](../usage.md#camera-only-observation). It starts the camera observation path. Close competing camera users. Inspect event ownership and image geometry as well as detector scores.

## Modify or extend

For a new gesture, extend detection/policy and the admitted request representation together. Keep capture metadata, owner-track episode and timestamp through the worker response. Test reused tracks, overlapping people, stale frames and scaled/cropped images. Adjusting a score threshold alone cannot repair an ownership or coordinate error.

Choose the intended result below. Each linked guide gives the edit order, connected files and acceptance checks.

| Desired change | Follow this path | Step-by-step guide |
| --- | --- | --- |
| Change the gesture or its temporal threshold | Landmarks → `GestureHistory.update` → request event | [Gesture changes](../development.md#add-or-change-a-gesture) |
| Change what happens after a valid request | `RequestGate` → mission request binding → physical flow | [Mission extension](../development.md#add-a-mission-capability) |

## Verify a change

From the repository root, after creating the [development environment](../development.md):

```bash
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_robot_flow.py'
```

## Diagnose a failure

Missing/stale camera information and unresolved ownership should stop admission. Use live camera observation for recognition behavior; synthetic flow tests exercise only the binding/control path.
