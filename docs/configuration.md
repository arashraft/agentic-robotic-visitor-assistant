# Configuration and runtime data

Use the file that owns the behavior you want to change. Parameters are spread across the dialogue, audio and native components because they run in separate environments.

## Configuration map

| Concern | Source file | Notes |
| --- | --- | --- |
| Paths, environments and prepared LLM tag | [scripts/common.py](../scripts/common.py) | Install-time layout; launchers also consume fixed deployed paths |
| Dialogue model and local endpoint | [app/fast_agent/model.py](../app/fast_agent/model.py) | `BASE`, `Model`; CLI `--model` can select a prepared local tag |
| Dialogue prompts | [app/fast_agent/prompts.py](../app/fast_agent/prompts.py) | Keep structured output contracts and control validation aligned |
| KB contact IDs/profile links | [app/contacts.yaml](../app/contacts.yaml) | IDs must agree with roster and request logic |
| Knowledge content | [app/knowledge](../app/knowledge) | Approved Markdown with validated metadata |
| Shared audio root and supervisor names | [native/visitor_assistant_demo/settings.json](../native/visitor_assistant_demo/settings.json) | `audio_root`, names and aliases |
| ASR selection | [shared_audio/config/visitor_assistant.json](../shared_audio/config/visitor_assistant.json) | `asr_model`, `asr_compute_type`, `models_dir` |
| Microphone and speaker | [shared_audio/config/system.yaml](../shared_audio/config/system.yaml) | PulseAudio preferences and recording timing |
| Navigation | [native/src/go1_navigation/config/navigation.yaml](../native/src/go1_navigation/config/navigation.yaml) | Speed, footprint, room bounds, freshness and camera topics |
| Model download identity | [config/model-assets](../config/model-assets) | Pinned model metadata and integrity records |

## Operator options

| Option | Meaning |
| --- | --- |
| `-JetsonIP`, `-RobotUser` | SSH destination and account |
| `-Stationary` | Speech/dialogue without navigation/camera |
| `-Observe` | Camera gesture observation |
| `-AvailableSupervisors none/arash/fallah/both` | Explicit availability for the run |
| `-FaceSource zed/realsense` | Identity face camera; RealSense needs calibration |
| `-Distance 2.0` | Requested interaction distance in metres |
| `-SoloTest -VisitorName Maya` | Private per-run role testing with one person |

See [usage](usage.md) for complete commands. Solo mode does not test discrimination between two different people. The launcher intentionally rejects `-PushToTalk`.

## Navigation profile

The supplied profile uses a flat, confirmed-clear room: hard bounds `x=[-2,5]`, `y=[-3,3]` metres; soft bounds `x=[-1,4]`, `y=[-2,2]`, in the initial frame. Default configured speed is `0.6 m/s`, approach speed `0.12 m/s`, and yaw speed `0.9 rad/s`. The footprint half-length/half-width are `0.40/0.30 m` with `0.04 m` padding.

Freshness limits in the source are cloud `0.5 s`, odometry `0.3 s`, command `0.2 s` and heartbeat `0.60 s`. These are configured checks, not measured stopping distances. Changes belong in the source YAML, followed by the target native build and controlled hardware verification. Do not edit generated build/install output as the source of truth.

## Persistent and derived data

| Data | Owner and lifetime | Public repository? |
| --- | --- | --- |
| Markdown KB and contact definitions | Maintainer-reviewed source | Yes, after content review |
| Session, request and outbox JSON | Dialogue/controller, per conversation/run | No |
| Confirmed visitor names | Recognition identity binding | No |
| Supervisor enrollment/gallery bindings | Enrollment, until deliberately replaced or incompatible | No |
| Run availability | Roster, current session with freshness checks | No |
| Face/body vectors | Recognition profile and gallery | No |
| `app/var/index/*.npz` | Rebuildable corpus/model-derived cache | No |
| Run logs and audio diagnostics | Runtime diagnostics | No |

Persistence uses JSON and NumPy artifacts; there is no external vector database or SQLite dependency in this path. `storage.atomic_json` and enrollment transactions coordinate writes. [State and diagnostics](modules/state.md) explains the code that owns them.

## Changes that are more than settings

Adding a supervisor ID affects CLI choices, availability parsing, roster/profile definitions and enrollment. Moving deployment directories affects setup, environment scripts and launchers. Replacing an identity model affects preprocessing, engine checks and stored galleries. Use the [development guide](development.md) for these changes instead of editing a single value and assuming the integration follows automatically.
