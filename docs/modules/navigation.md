# Navigation and following

Navigation turns the person selected by the mission into a usable approach or following goal. It manages coordinate transforms, target updates, planning and recovery while keeping movement inside the configured room boundaries.

The [mission](mission.md) chooses whom to reach and when; this layer handles how to approach. Velocity commands continue through the [driver and motion guards](driver.md), where freshness and motion permission are checked separately. Start here for target geometry, following distance or lost-target behavior.

[Architecture](../architecture.md) · [All modules](../modules.md) · [Development](../development.md)

## Following is a goal-management problem

`RobotMission` inherits the people/following/continuous-goal machinery. Its dialogue flow selects the person and next interaction stage. The following layer converts observations into an approach/follow goal; the continuous-goal layer manages planner/controller work and holds. The dialogue worker never publishes a velocity.

| Component | Internal responsibility |
| --- | --- |
| `zed_adapter.py` | Camera/start/robot transforms, tracking/startup checks and boundary publication |
| `PeopleMission` | Target identity, embedding requests, recognition/search state |
| `HumanFollower` | Track ingestion, target lock, viewpoint/reposition decisions and following control |
| `ContinuousConsole` | Goal replacement, asynchronous planning/control actions, pause/resume and runtime holds |
| `live_world.cpp` | Live scene representation and collision/command checks |
| Nav2 nodes | Planning and controlled following of valid paths |
| Lease bridge and driver | Permission, freshness, telemetry and SDK command boundary |

Read [HumanFollower.ingest_people](../../native/src/go1_navigation/scripts/human_follow.py#L243), then `control_tick`, when the robot sees a target but chooses an unexpected approach. Read [ContinuousConsole.set_goal](../../native/src/go1_navigation/scripts/continuous_goal.py#L112), `poll_actions` and `tick` when a good target goal does not result in active motion. Identity loss and planner failure are different causes and should not share an automatic remedy.

## Coordinates, observations and boundaries

A camera observation carries frame and capture-time meaning. The adapter converts that observation using the corresponding pose/transform, rather than treating image coordinates as a robot-frame waypoint. Startup tracking readiness, stale odometry, a changed frame and a goal outside the room can all block otherwise plausible coordinates.

The supplied rectangular room is a deployment configuration: hard bounds are x=[-2, 5], y=[-3, 3] metres; soft bounds are x=[-1, 4], y=[-2, 2]. These values belong to the configured start frame and must be reviewed for another room. Speed/approach limits, footprint, stopping clearance and sensor freshness are also coupled inputs to goal validity and command checking.

## Velocity path and permission

```mermaid
flowchart TD
    N[Nav2 controller] --> S[Velocity smoother]
    S --> P[Mission profile cap]
    P --> W[Live-world collision check]
    W --> L[Lease and health gate]
    H[Operator heartbeat] --> L
    T[Telemetry and posture] --> L
    L --> D[Go1 driver]
```

The profile cap is applied to upstream intent before collision prediction. `LiveWorld` evaluates the profiled command; the lease bridge applies health/freshness/final permission before forwarding it. The bridge does not refresh a missing upstream command from a timer. See [driver internals](driver.md#command-path-and-final-gates) for the exact stage and hold checks.

## Search, loss and recovery

Following needs a fresh target; target search needs bounded movement and a saved identity; planner failure needs goal/action handling; ineffective commanded motion needs the explicit recovery path. The source separates these in following/search helpers, `ContinuousConsole` and the lease bridge's motion-response state.

Changing a recovery behavior therefore requires reading both the reason producer and the permitted next action. A target returning to view does not by itself clear every latched driver condition. Use status fields to identify whether the hold belongs to target tracking, localization, planning, collision checks, operator link or measured motion response before modifying limits.

## Implementation

| File | Responsibility |
| --- | --- |
| [native/src/go1_navigation/launch/navigation.launch.py](../../native/src/go1_navigation/launch/navigation.launch.py) | ROS node and Nav2 launch wiring |
| [native/src/go1_navigation/scripts/people_mission.py](../../native/src/go1_navigation/scripts/people_mission.py) | Person-directed mission state and embedding interface |
| [native/src/go1_navigation/scripts/human_follow.py](../../native/src/go1_navigation/scripts/human_follow.py) | Target following layer |
| [native/src/go1_navigation/scripts/continuous_goal.py](../../native/src/go1_navigation/scripts/continuous_goal.py) | Continuous goal management |
| [native/src/go1_navigation/scripts/zed_adapter.py](../../native/src/go1_navigation/scripts/zed_adapter.py) | Camera-to-start/robot coordinate conversion |
| [native/src/go1_navigation/src/live_world.cpp](../../native/src/go1_navigation/src/live_world.cpp) | Live navigation world from observations |
| [native/src/go1_navigation/scripts/follow_routes.py](../../native/src/go1_navigation/scripts/follow_routes.py) | Following viewpoint and route choices |
| [native/src/go1_navigation/config/navigation.yaml](../../native/src/go1_navigation/config/navigation.yaml) | Room, speed, footprint and freshness parameters |

## Inputs, outputs and connections

| Boundary | Contract |
| --- | --- |
| Receives | Robot/camera localization, live scene observations, target and mission goal |
| Coordinates | Native following/search/recovery with Nav2 planning/control |
| Produces | Checked goal/velocity behavior passed through the leased driver boundary |

## Use this module

Build the target native stack and wait for `NAV_READY` through the service logs. Use the operator mission console for movement, as described in [usage](../usage.md). The presence of a systemd process alone does not prove camera, driver and navigation readiness.

## Modify or extend

Change source `navigation.yaml` for speed, footprint or boundary parameters, then rebuild generated/native outputs on the Jetson. For following changes, start with `follower_core.py`/`follow_routes.py`; for search, inspect `search_map.py`/`search_runtime.py`. Preserve frame conventions, goal validity and recovery ownership. Validate behavior on hardware after host/ROS tests.

Choose the intended result below. Each linked guide gives the edit order, connected files and acceptance checks.

| Desired change | Follow this path | Step-by-step guide |
| --- | --- | --- |
| Change distance, room limits or routes | Launch option or native YAML → geometry → native checks | [Navigation changes](../development.md#change-navigation-and-following) |
| Add a new destination to an encounter | Authorized task → flow state → validated goal operation | [Mission extension](../development.md#add-a-mission-capability) |

## Verify a change

From the repository root, after creating the [development environment](../development.md):

```bash
.venv/bin/python native/tools/test_offline.py
```

## Diagnose a failure

Distinguish stale localization, target loss, invalid goal, failed startup and ineffective motion using their native status. Operator goal utilities operate within a leased session; they are not independent motion authorization.
