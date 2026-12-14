# Driver and motion guards

This is the final boundary between a requested movement and the Go1 motor interface. It applies command freshness, motion permission, telemetry and posture checks before allowing the robot to move.

A valid path from [navigation](navigation.md) is only one prerequisite. The lease bridge and C++ driver also depend on the live operator link and other runtime conditions. When the robot remains stopped, trace the velocity chain and its reported gates before changing the planner or bypassing a check.

[Architecture](../architecture.md) · [All modules](../modules.md) · [Development](../development.md)

## Command path and final gates

[Bridge.smoothed](../../native/src/go1_navigation/scripts/lease_bridge.py#L110) validates finite, bounded velocity components and applies the current people-motion profile before publishing `cmd_vel_profiled` as a stamped command. The profile is applied only once per incoming smoothed sample. It does not create motor permission or keep a missing upstream sample alive.

The live-world checker returns `cmd_vel_checked`. [Bridge.checked](../../native/src/go1_navigation/scripts/lease_bridge.py#L162) validates it again and records its arrival time. [Bridge.tick](../../native/src/go1_navigation/scripts/lease_bridge.py#L408) begins every cycle with zero output; it permits nonzero output only after the active lease and health conditions pass.

| Gate in the bridge | Consequence of failure |
| --- | --- |
| More than one motor-command publisher | Latch `MULTIPLE_MOTOR_PUBLISHERS` |
| Operator link not motion-ready | Pause/scale according to link state |
| Driver fault or stale/not-ready posture | Latch a fault or hold readiness |
| Perception frame fault or invalid/stale perception | Latch frame faults or pause |
| Fatal/stale/blocked map guard | Latch fatal conditions or pause |
| Nav2 inactive/stale or odometry stale | Pause |
| Bridge execution gap over 0.25 seconds | Zero output for executor gap |
| Checked command older than 0.20 seconds | Zero output for stale command |
| Commanded motion produces a monitored failure | Hold with motion-response/recovery details |

These timings describe the checked-in implementation, not measured braking time. The C++ driver still owns SDK telemetry, posture and command-deadline behavior after the Python gate.

## Arming has an identity

[Bridge.arm](../../native/src/go1_navigation/scripts/lease_bridge.py#L253) checks readiness, creates a new arm lease ID and replies with `ARM_ACK_V1`, that ID and an acknowledgement timestamp. Status and service responses travel over separate DDS channels, so the identity establishes which arm operation a status belongs to. A client request timestamp alone cannot distinguish queued pre-arm status.

Arming resets the people profile and command age; it does not reuse an old velocity. The initial state is `ARMED_WAITING_MISSION`. A running native service is therefore different from an armed motion session.

## Diagnose the whole velocity chain

`motion_status` includes planned, permitted, sent and measured motion plus per-stage ages, operator-link status, arm identity, guard reasons and recovery state. Compare these stages in order. A nonzero Nav2 intent with zero permitted output points toward a gate; nonzero permitted/sent output without expected measured response points toward motion-response/robot behavior. Do not infer physical movement from the planner output alone.

To change this boundary, read command producers and consumers together, including the native deadline/posture/telemetry headers. Keep invalid values, stale samples, process gaps and recovery ordering explicit. Host tests validate logic; the target ROS/DDS gates and controlled hardware checks are still required for a changed motion path.

## Implementation

| File | Responsibility |
| --- | --- |
| [native/src/go1_navigation/scripts/runtime_link.py](../../native/src/go1_navigation/scripts/runtime_link.py) | Operator link and runtime command transport |
| [native/src/go1_navigation/scripts/lease_bridge.py](../../native/src/go1_navigation/scripts/lease_bridge.py) | Heartbeat, motion profile and arm/stop/recovery services |
| [native/src/go1_navigation/src/go1_driver.cpp](../../native/src/go1_navigation/src/go1_driver.cpp) | Unitree SDK command/telemetry boundary |
| [native/src/go1_navigation/include/go1_navigation/command_deadline.hpp](../../native/src/go1_navigation/include/go1_navigation/command_deadline.hpp) | Command freshness |
| [native/src/go1_navigation/include/go1_navigation/posture_gate.hpp](../../native/src/go1_navigation/include/go1_navigation/posture_gate.hpp) | Physical posture checks |
| [native/src/go1_navigation/include/go1_navigation/telemetry_recovery.hpp](../../native/src/go1_navigation/include/go1_navigation/telemetry_recovery.hpp) | Telemetry loss/recovery |

## Inputs, outputs and connections

| Boundary | Contract |
| --- | --- |
| Receives | Native navigation commands, operator lease/heartbeat and robot telemetry |
| Checks | Freshness, permitted motion, posture and ordered startup/shutdown |
| Sends | Validated commands through the Unitree SDK |

## Use this module

Use the documented operator console and service controls. Keep the console/heartbeat alive during a moving session. Close the session normally and use the explicit service stop command when stopping the service. Follow the hardware stop procedure for immediate physical intervention.

## Modify or extend

A driver or lease change requires tracing both the producer and consumer of commands, including timestamps and frame/type. Keep protocol freshness, invalid-command behavior and recovery ordering explicit. Run the native target build and ROS/DDS gates after source edits, then assess controlled physical behavior; updating a checksum does not validate a stop gate.

Choose the intended result below. Each linked guide gives the edit order, connected files and acceptance checks.

| Desired change | Follow this path | Step-by-step guide |
| --- | --- | --- |
| Change command/profile or permission logic | Velocity producer → lease bridge → C++ gate/receiver | [Movement changes](../development.md#change-navigation-and-following) |
| Change installed native dependencies | Target requirements → build → diagnostic gate | [Build and deployment](../development.md#change-dependencies-or-deployment-paths) |

## Verify a change

From the repository root, after creating the [development environment](../development.md):

```bash
.venv/bin/python native/tools/test_offline.py
```

## Diagnose a failure

The host suite compiles seven C++ checks alongside native Python tests; none measures real stopping distance or SDK transport timing on the robot. Inspect motion/telemetry hold reasons rather than loosening timeouts to suppress symptoms.
