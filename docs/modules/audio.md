# Speech and audio

Speech is both an interface and a delivery process. This module listens to the visitor, converts speech to text, speaks the response and remembers which output is still waiting to be played. A generated sentence and a completed spoken response are different events.

Whisper and Piper handle transcription and synthesis. The controller connects those operations to [dialogue](dialogue.md), keeps the supervisor’s reply as a draft until confirmation, and lets the [mission](mission.md) advance after the required delivery acknowledgement. Start with the stationary speech mode before investigating a moving exchange.

[Architecture](../architecture.md) · [All modules](../modules.md) · [Development](../development.md)

## Speech operations and dialogue state

The audio worker performs recording/transcription and synthesis/playback. The controller owns the meaning of the exchange: who is being addressed, which question is active, whether a supervisor reply is a draft, and which output remains undelivered. A transcript enters the engine or the staff-reply path according to that controller state.

Whisper supplies recognized text; Piper supplies generated audio. The surrounding worker transport handles operation IDs, completion and interruption. Replacing ASR or TTS should preserve these operation contracts and the distinction between generation, playback completion and audience acknowledgement.

## Delivery is a transaction

Start with [Controller.queue](../../app/audio_agent/controller.py#L91), [Controller.accept_turn](../../app/audio_agent/controller.py#L108) and [Controller.playback](../../app/audio_agent/controller.py#L124).

| Step | Stored state | Commit rule |
| --- | --- | --- |
| Queue | Outbox `id`, `text`, `remaining`, `kind`, `after`; proposed session for a visitor turn | Reject a second outbox while this one exists |
| Play | Worker speaks the saved remainder | Generating audio is insufficient |
| Interrupted/failed playback | Preserve the outbox and a validated remaining suffix | Keep current committed phase/session |
| Successful visitor-turn playback | Replace committed session with the proposal | Activate its request and enter the queued next phase |
| Successful supervisor-question playback | Mark question played | Accept a reply in `STAFF_REPLY` |
| Successful visitor-reply playback | Mark reply delivered, clear active request/draft | Resume visitor dialogue |

An acknowledgement with the wrong outbox ID is rejected. This prevents an old completed playback from committing a newer response. Persistence writes both the session file and `last_session.json` through atomic replacement with flush/fsync. A restart can find the pending output instead of generating the turn again.

For robot speech, the bridge adds another condition: the recorded successful playback must belong to the same physical speaker binding and remain recent when acknowledged. [Mission delivery](mission.md#speech-acknowledgement-and-physical-identity) explains that layer.

## Supervisor readback

`staff_reply` saves a draft and queues its readback. The next accepted input is confirmation, replacement, append or cancellation. Only confirmation marks the reply received/confirmed and queues the acknowledgement leading back to the visitor. The readback matters because ASR errors can change the instruction the robot later delivers.

Confirmation is separate from hearing the answer. Similarly, successful playback does not establish acoustic comprehension. The implementation records delivered output and visual/operator role context, not a measured understanding of the speech.

## Recovery cases to follow in code

| Symptom | Inspect | Expected boundary |
| --- | --- | --- |
| Response repeats after interruption | Outbox ID, `remaining`, playback result | Resume saved output; do not commit an unfinished turn |
| Supervisor answer was not accepted | `draft_reply`, phase and confirmation decision | Draft remains unconfirmed until an accepted confirmation |
| Audio operation timed out | Resident-client response ID and process state | Unknown operation completion closes the worker group |
| Restart resumes with the wrong role | `resume_role_check`, active request and confirmed reply | Pause and re-establish role before speaking/listening |
| Robot advances before speech is finished | `FastFlow.completed`, bridge acknowledgement | Follow-up movement waits for delivery commit |

For a new playback backend, return truthful completion and interruption information. Do not return success merely because synthesis finished or samples were enqueued. For an ASR change, test silence, partial utterances, corrections and short confirmations in addition to ordinary questions.

## Implementation

| File | Responsibility |
| --- | --- |
| [app/audio_agent/controller.py](../../app/audio_agent/controller.py) | Controller.queue, playback and conversation phases |
| [app/audio_agent/client.py](../../app/audio_agent/client.py) | Speech client and cancellation |
| [app/tools/audio_worker.py](../../app/tools/audio_worker.py) | Application adapter for shared speech implementation |
| [native/supervisor_enrollment/audio_worker.py](../../native/supervisor_enrollment/audio_worker.py) | Whisper/Piper speech operations |
| [shared_audio/audio/live_audio.py](../../shared_audio/audio/live_audio.py) | Microphone and playback primitives |
| [native/visitor_assistant_demo/turn_audio.py](../../native/visitor_assistant_demo/turn_audio.py) | Track saved/unspoken speech after interruption |
| [native/visitor_assistant_demo/physical_audio.py](../../native/visitor_assistant_demo/physical_audio.py) | Physical speech coordination |

## Inputs, outputs and connections

| Boundary | Contract |
| --- | --- |
| Receives | Listen/speak requests and queued response text from the controller |
| Uses | PulseAudio devices, Whisper CUDA transcription and Piper CPU synthesis |
| Returns | Transcript or playback/error result for the controller to acknowledge |

## Use this module

Run the [stationary speech command](../usage.md#stationary-speech-test) first. Device preferences/capture timing live in `shared_audio/config/system.yaml`; ASR selection is in `shared_audio/config/visitor_assistant.json`. Use `/pause`, `/retry` and `/status` to inspect recovery without a moving mission.

## Modify or extend

For microphone changes, update the actual PulseAudio preference and test capture/playback as the robot user. For ASR changes, prepare the new local model before changing `asr_model`/compute type. Keep playback receipts and outbox IDs stable when changing synthesis. A new audio backend must report whether output was actually played, including interruption, rather than only whether synthesis succeeded.

Choose the intended result below. Each linked guide gives the edit order, connected files and acceptance checks.

| Desired change | Follow this path | Step-by-step guide |
| --- | --- | --- |
| Change microphone, capture timing, ASR or voice | Shared config → `Speech` loader/overrides → playback contract | [Audio changes](../development.md#change-speech-and-audio) |
| Change when a spoken turn becomes committed | `Controller.queue` / `playback` → bridge acknowledgement → flow | [Delivery and mission](../development.md#add-a-mission-capability) |
| Add a saved audio/session field | Controller defaults → validation → save/resume | [Persisted state](../development.md#change-persisted-state) |

## Verify a change

From the repository root, after creating the [development environment](../development.md):

```bash
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_audio_runtime.py'
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_audio_handoff.py'
```

## Diagnose a failure

Inspect source/sink availability in the robot user's PulseAudio session. SSH/root environment differences can hide devices. Hardware listening and interrupted playback still need target tests; text/worker mocks do not measure speech quality.
