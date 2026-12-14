# Modifying and extending the project

Start with the behavior you want to change, then follow its path through the code. The guides below identify the first edit, the connected files that must agree with it, the checks to run and the result to look for. They distinguish a content or configuration change from a change to the robot’s behavior.

Each source link opens the actual file; function links open the corresponding line in the interactive guide. The examples describe changes a reader can make. They have not been applied to the robot software bundled here.

## Common changes

Choose the closest goal. For a change spanning several rows, complete the smallest relevant path first, then follow the connected module links.

| Desired change | Scope | Starting point | Change guide |
| --- | --- | --- | --- |
| Add lab facts, a project or a new organization | Content | `app/knowledge/` and `contacts.yaml` | [Add knowledge](#add-knowledge) |
| Change answer length, tone or dialogue interpretation | Behavior | `prompts.py`, `Engine.resolve` and `Engine.answer` | [Modify dialogue behavior](#modify-dialogue-behavior) |
| Improve evidence ranking or follow-up relevance | Behavior | `Knowledge._search_locked` and retrieval worker | [Tune retrieval](#tune-retrieval) |
| Add another supervisor or change who is available | Integration | Contacts, roster, launchers and enrollment | [Add a supervisor](#add-a-supervisor) |
| Change contact selection, consent or repeated requests | Behavior | `consultation.py` and `controls.normalize` | [Change consultation rules](#change-consultation-rules) |
| Tune microphone capture or replace ASR/TTS | Configuration | Shared audio settings and `Speech` | [Change speech and audio](#change-speech-and-audio) |
| Try another local language model | Integration | `Model`, CLI options and robot worker launch | [Replace the language model](#replace-the-language-model) |
| Add a gesture or change when a wave is accepted | Behavior | `GestureHistory.update`, ownership and admission | [Add or change a gesture](#add-or-change-a-gesture) |
| Add a physical step to a visitor encounter | Integration | `FastFlow`, `Bridge` and the mission port | [Add a mission capability](#add-a-mission-capability) |
| Change following distance, room limits or movement | Configuration | Console options, `FollowGeometry`, navigation YAML | [Change navigation and following](#change-navigation-and-following) |
| Replace body/face recognition models | Integration | GPU backend, model signature and gallery | [Replace an identity model](#replace-an-identity-model) |
| Add a tool or a worker operation | Integration | `MissionClient.call` and `Bridge.operation` | [Add a worker operation](#add-a-worker-operation) |
| Add a saved field or change restart behavior | Integration | Session owner, validation and resume logic | [Change persisted state](#change-persisted-state) |
| Add dependencies or move the installation | Integration | Environment requirements and deployment layout | [Change dependencies or deployment paths](#change-dependencies-or-deployment-paths) |

## Before editing

Work in the source checkout. Repository paths in this page are relative to its root. They are different from the installed paths used by the Jetson launchers.

| Source in this repository | Installed component |
| --- | --- |
| `app/` | `/mnt/nvme/projects/go1_langgraph/go1_fast_robot_r1` |
| `native/` | `/mnt/nvme/projects/go1_ros_people_v1` |
| `shared_audio/` | `/mnt/nvme/projects/go1_simple_demo` |

For host tests, create a development environment from the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements/review.txt
```

This environment supports source and controlled-response tests. The [installation guide](installation.md) sets up the separate Jetson environments for real models, cameras, speech and ROS. Test commands below run from the repository root unless a block explicitly changes directory. A new test name mentioned as a proposed addition is not an existing test supplied by this package.

Before changing code, write one input and the expected observable result. For example: “After accepting a pending request, the recipient and question stay the same,” or “An interrupted reply remains queued.” Keep that example beside the edit and turn it into a regression test where the behavior is decided.

## Add knowledge

**Change type:** reviewed content. The main edit is Markdown; no new graph node or language-model training is needed.

### Edit in this order

1. Copy [examples/knowledge/new-project.md](../examples/knowledge/new-project.md) into `app/knowledge/projects/` under a new filename. Give the document a unique `id`, real source, title and review date. Keep it `draft` while writing.
2. Write the actual facts under meaningful headings. Add aliases people are likely to say. Use existing contact IDs only when those people are documented contacts for this subject. Follow [the metadata contract](knowledge-base.md#add-a-document).
3. Review the facts, then set `status: approved`. Validate the corpus and inspect retrieval before changing any dialogue prompt.
4. Refresh the source manifest after review. After staging the changed application, build the Jetson index with the commands in [knowledge-base maintenance](knowledge-base.md#build-the-actual-vector-index). A new corpus needs an index with the matching corpus and encoder signature.

```bash
cp examples/knowledge/new-project.md app/knowledge/projects/my-project.md
# Edit my-project.md and review its facts before approving it.
.venv/bin/python scripts/kb.py validate
.venv/bin/python scripts/kb.py search --query "my project"
```

Replace the search phrase with the real project name. Validation should remain true, and lexical inspection should return the intended document with its source. Lexical inspection does not exercise the CUDA encoder or reranker.

### Check the result

In installed text chat, ask one supported question, one follow-up and one lab-specific question the document cannot answer. Inspect the answer’s source IDs and the selected documents. The missing fact should remain unknown. A confirmed supervisor reply is not automatically a KB update; publish it as reviewed content only if it belongs in the permanent knowledge base.

When adapting this repository to another organization, review the supplied lab documents and contact profiles together. Keep the required organization document ID `lab-lab-overview` unless you deliberately change [Knowledge.__init__](../app/fast_agent/knowledge.py#L17) and its tests. See [knowledge internals](modules/knowledge.md).

## Modify dialogue behavior

**Change type:** wording changes usually stay in the answer prompt; new decisions cross interpretation, validation and delivery.

| Desired result | First edit | Connected code |
| --- | --- | --- |
| Shorter, clearer or differently phrased answers | `ANSWER` in [app/fast_agent/prompts.py](../app/fast_agent/prompts.py) | [Engine.answer](../app/fast_agent/engine.py#L555) supplies the style and token budget; [app/fast_agent/parts.py](../app/fast_agent/parts.py) formats evidence-labelled parts |
| Different interpretation of a visitor request | `REFERENCE` and `reference_schema` in `prompts.py` | [normalize](../app/fast_agent/controls.py#L231) constrains control language; [bind](../app/fast_agent/context.py#L58) binds references |
| A new decision/action | Schema, normalization and [Engine.finalize](../app/fast_agent/engine.py#L921) | Controller and mission consumers must understand it; use the mission and worker guides below |

### Edit in this order

1. For wording only, edit the relevant sentences in `ANSWER`. As a small example, replace its BRIEF wording with “Lead with the answer. Use one or two short sentences and at most 35 words total unless detail was requested.” This is a prompt instruction, not a strict word-count guarantee.
2. Keep the response schema and evidence categories intact. The informational writer still returns `action: NONE`; a friendlier tone must not become permission to consult someone.
3. Use [app/tests/test_answer_quality.py](../app/tests/test_answer_quality.py) as the place for answer-behavior regressions. For interpretation changes, use [app/tests/test_dialogue_controls.py](../app/tests/test_dialogue_controls.py) and [app/tests/test_reference_binding.py](../app/tests/test_reference_binding.py). Scripted model responses test the application’s handling of output, not whether the new prompt reliably elicits it.
4. Run the installed text dialogue with supported, unknown, general-definition, follow-up and changed-subject questions. Inspect the structured output as well as the sentence the robot speaks.

```bash
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_answer_quality.py'
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_dialogue_controls.py'
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_reference_binding.py'
```

### Check the result

A style change should alter wording while preserving source attribution, the bound visitor question and consultation state. If you add an interpreted field, update its schema, normalization, consumers and failure defaults together. [Dialogue internals](modules/dialogue.md) explain the six graph nodes and the proposed-session boundary.

## Tune retrieval

**Change type:** ranking and evidence selection. First distinguish “the right passage was never found” from “it was found but omitted from the answer context.”

| Symptom | Start here | Follow the output into |
| --- | --- | --- |
| Wrong passage boundaries or metadata | [app/fast_agent/corpus.py](../app/fast_agent/corpus.py) | Passage IDs, source sections and index signatures |
| Relevant passage absent from candidates | [app/fast_agent/retrieval.py](../app/fast_agent/retrieval.py) and [app/tools/text_worker.py](../app/tools/text_worker.py) | Dense/lexical fusion and cross-encoder candidates |
| Earlier subject crowds out the current question | [Knowledge._search_locked](../app/fast_agent/knowledge.py#L97) | Current-query reservation, focus documents and evidence budget |
| Correct evidence, misleading answer | [Engine.answer](../app/fast_agent/engine.py#L555) | Prompt and part attribution; use the dialogue guide |

### Edit in this order

1. Save a small question set with the expected document IDs: direct topic, paraphrase, follow-up, new subject after an unrelated exchange, and a question with no documented answer.
2. Inspect lexical results, then the actual dense/reranked evidence in a live text run. Record IDs and retrieval routes before changing counts or scores.
3. Change one stage. For example, if a long source crowds out current evidence, change selection or the evidence budget in `Knowledge._search_locked`; changing the encoder is a different experiment.
4. If corpus parsing or the encoder changes, rebuild the derived index. Preserve document/section ownership and local source IDs when changing caches or serializers.

```bash
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_current_query_evidence.py'
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_retrieval_isolation.py'
```

### Check the result

The current question should retain appropriate evidence after an unrelated previous topic. Inspect `current_evidence_retained`, evidence origins and omitted passages; a plausible final answer alone cannot establish that ranking improved. The [retrieval reference](modules/knowledge.md#ranking-and-evidence-assembly) records the existing candidate counts, fusion and prompt limits.

## Add a supervisor

**Change type:** integration. Expertise, configured identity, enrollment and run availability are separate records.

Use one stable ID everywhere. For illustration, `alex` below is a proposed new ID, not a person already configured in this repository.

| Edit together | What must agree |
| --- | --- |
| [app/contacts.yaml](../app/contacts.yaml) | Add `people.alex` with name, aliases and existing approved `profile_documents` IDs |
| Approved profile/project documents under `app/knowledge/` | Document the person’s actual role/expertise; set matching `contacts` metadata |
| [native/visitor_assistant_demo/settings.json](../native/visitor_assistant_demo/settings.json) | Add the same ID under `supervisors`, with unambiguous name/aliases |
| [app/robot_console.ps1](../app/robot_console.ps1) | Extend `AvailableSupervisors` validation and explain the new selection format |
| [app/robot_remote.sh](../app/robot_remote.sh) | Accept the same selection syntax before passing it to the native CLI |
| [native/visitor_assistant_demo/cli.py](../native/visitor_assistant_demo/cli.py) | Update `availability --id` and `session --available` choices |
| [session_roster](../native/visitor_assistant_demo/roster.py#L178) | Update allowed selections and their expansion to IDs |

### Edit in this order

1. Add the reviewed profile and configuration entries. Confirm KB validation accepts the profile IDs and contact references.
2. Choose an availability syntax and implement it consistently through the table above. The text/audio helper [roster](../app/cli.py#L23) already accepts comma-separated configured IDs and expands `both` to all KB people. Native `session_roster` currently expands `both` to the literal pair `arash` and `fallah`. Resolve that discrepancy when extending the set; do not assume it generalizes automatically.
3. Check the complete path with a source search, including help text and tests. Preserve names used as robot login accounts; a search result containing `arash` is not necessarily a supervisor selection.
4. Add tests for the new ID, an unknown ID, mixed availability, ambiguous aliases, missing enrollment and a gallery from an incompatible model. Start with the enrollment tests, runtime contracts and bridge tests listed below.
5. On the installed system, initialize the configured names, enroll the person through the capture/confirmation flow, and explicitly select availability for the run. Use [the enrollment procedure](usage.md#enroll-the-supervisor-first) after the new choices are implemented.

```bash
rg -n 'arash|fallah|both|AvailableSupervisors|--available' app native/visitor_assistant_demo native/supervisor_enrollment
.venv/bin/python scripts/kb.py validate
PYTHONPATH=native .venv/bin/python -m unittest discover -s native/supervisor_enrollment/tests
.venv/bin/python -m unittest discover -s tests -p 'test_runtime_contracts.py'
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_robot_bridge.py'
```

### Check the result

A relevant question should offer the new contact because of documented expertise. The person becomes physically eligible only after the enrolled binding, model compatibility and run availability pass. An unavailable relevant person must not be silently replaced by an unrelated available person. See [enrollment](modules/enrollment.md) and [consultation](modules/consultation.md).

## Change consultation rules

**Change type:** dialogue policy. Decide whether you are changing expertise selection, interpretation of permission, or the identity of a request.

### Edit in this order

1. For expertise, fix reviewed contact metadata first. [attach_choices](../app/fast_agent/consultation.py#L309) groups source-owned candidates; [Engine.contact](../app/fast_agent/engine.py#L653) chooses among them. Availability is checked separately.
2. For new consent wording, update [analyze](../app/fast_agent/controls.py#L84) and [normalize](../app/fast_agent/controls.py#L231), with compatible interpretation instructions in `prompts.py`. Examples to distinguish include a direct instruction, a recommendation request, a conditional instruction and a refusal.
3. Preserve the question packet through [bind_resolved_question](../app/fast_agent/consultation.py#L179). An acceptance of an existing offer should retain that offer’s question and recipient. A new subject needs a new binding.
4. If a new field changes what makes two requests equivalent, update [task_key](../app/fast_agent/consultation.py#L234) and the stored record/consumer together. Repeating the same request should reuse its receipt rather than create another delivery.

```bash
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_consultation_context.py'
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_mixed_requests.py'
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_request_idempotency.py'
```

### Check the result

Trace `question`, `person`, permission, request ID and outbox together. Test “yes” to an existing offer, “no,” a different subject, an unavailable contact, and a request that also asks an information question. `SUBMITTED` records authorization; [audio](modules/audio.md) and [mission](modules/mission.md) still own physical delivery.

## Change speech and audio

**Change type:** configuration for devices/model selection; code for worker overrides or a new backend.

| Desired change | Edit first | Check the actual consumer |
| --- | --- | --- |
| Microphone/speaker device | `audio.capture_source`, `audio.playback_sink` and preferred keywords in [shared_audio/config/system.yaml](../shared_audio/config/system.yaml) | [shared_audio/audio/live_audio.py](../shared_audio/audio/live_audio.py) and [Speech.__init__](../native/supervisor_enrollment/audio_worker.py#L61) |
| End-of-utterance timing | Shared capture defaults, then `Speech.__init__` | This worker sets `self.mic.end_silence = 0.8`; changing YAML alone will not override it |
| Whisper model/precision | [shared_audio/config/visitor_assistant.json](../shared_audio/config/visitor_assistant.json) | `Speech.__init__` checks CUDA compute support and loads the local model |
| Piper voice or audio backend | `Speech` and its model paths | Playback completion/interruption must still reach the controller |

### Edit in this order

1. Confirm which setting the running worker reads. The shared YAML’s `end_silence_seconds` is a useful example of why constructor overrides matter.
2. Prepare replacement model/voice assets using [model preparation](installation.md#prepare-models). Then change configuration or the loader. A filename or model name alone does not install weights.
3. Preserve listen/speak operation fields, outbox IDs and truthful playback results. [Controller.playback](../app/audio_agent/controller.py#L124) commits delivered state; synthesis completion alone must not trigger it.
4. Run stationary speech with ordinary questions, short “yes/no” replies, silence, a corrected supervisor reply and interrupted playback before trying a moving encounter.

```bash
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_audio_runtime.py'
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_audio_handoff.py'
```

### Check the result

Inspect the startup device/model report, transcript, saved outbox remainder and acknowledgement. After interruption, the committed phase should wait while the remaining output stays available. [Speech internals](modules/audio.md#delivery-is-a-transaction) describe that transaction.

## Replace the language model

**Change type:** model integration. Keep the Ollama structured-output contract and the application’s turn deadlines.

### Edit in this order

1. Prepare a local model compatible with the existing Ollama interface. [Model.__init__](../app/fast_agent/model.py#L23) maps `base` to the project’s configured model and otherwise accepts a model name. [Model.check](../app/fast_agent/model.py#L46) checks local installation and residency; it does not download a missing model.
2. Start in installed text mode with the existing `--model` option. Use the same question and consent cases as the dialogue guide. `--switch-model` only unloads the two recognized visitor-model aliases; it is not permission to evict arbitrary resident models.
3. For the moving robot, trace [MissionClient.__init__](../app/robot_agent/client.py#L11) to [app/robot_worker.py](../app/robot_worker.py). The worker supports `--model`, but the current client command does not pass it. Add and test that option through the chosen launcher/client path if you need a different robot-worker model.
4. Measure stage durations and malformed/interrupted output. [Engine.budget](../app/fast_agent/engine.py#L136) shares a whole-turn deadline across stages; increasing one stage limit does not add time to the whole turn.

```bash
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_transport.py'
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_generation_recovery.py'
```

### Check the result

Confirm the startup report names the intended model, normal turns return the required schema, and failures do not grant consent or execute a partial action. Evaluate real answers separately from controlled transport tests. Preserve the local-service boundary unless deliberately redesigning it; this guide does not add a cloud backend.

## Add or change a gesture

**Change type:** detection and temporal admission. A new label alone is insufficient if the request gate never sees a valid event.

### Edit in this order

1. Decide whether the existing hand landmarks can describe the gesture. [native/visitor_assistant_demo/gesture_model.py](../native/visitor_assistant_demo/gesture_model.py) produces observations; [open_hand](../native/visitor_assistant_demo/gesture_policy.py#L18) and [GestureHistory.update](../native/visitor_assistant_demo/gesture_policy.py#L67) interpret shape and motion over time. A different visual model also needs preprocessing and worker changes.
2. Define the new temporal rule in the policy. Preserve capture time, epoch and body-relative geometry; camera/body movement must not masquerade as a wave.
3. Carry the existing event contract through the worker: `track`, `confirmed`, `front_region`, `first_capture_s`, `last_capture_s` and a descriptive gesture label. [RequestGate.select](../native/visitor_assistant_demo/requests.py#L15) uses confirmation, ownership-related fields and freshness, not a special meaning attached to the gesture label.
4. Read [native/visitor_assistant_demo/gesture_binding.py](../native/visitor_assistant_demo/gesture_binding.py) and [RobotMission.choose_gesture](../native/visitor_assistant_demo/robot_mission.py#L447) before changing association. Two overlapping candidate owners, an old frame or a reused track must not produce an arbitrary visitor request.
5. Add direct policy tests with landmark/time sequences for your new rule, then use [camera-only observation](usage.md#camera-only-observation) to assess real detection. The existing robot-flow tests exercise orchestration; they do not establish detection accuracy or fully test a new gesture policy.

### Check the result

Test one clear gesture, an incomplete gesture, no gesture, two overlapping people, stale timestamps and a repeated request after completion. A valid gesture should produce one admitted request for the intended person; the negative cases should not select someone. Start a new policy test beside the appropriate subsystem’s tests, and include it in the test runner you use.

## Add a mission capability

**Change type:** behavior spanning conversation, worker results and physical movement. There is no general plug-in registry for arbitrary new actions; the integration points are explicit.

| Responsibility | Edit location | What crosses the boundary |
| --- | --- | --- |
| Decide what the request means | [app/fast_agent/engine.py](../app/fast_agent/engine.py) and control/schema code | Validated proposed result, still awaiting delivery |
| Validate the active encounter/task | [Bridge.operation](../app/robot_agent/service.py#L452) and command/route handlers | Session/task IDs and fresh physical proof |
| Schedule a physical step without blocking | [FastFlow](../app/robot_agent/flow.py#L6) plus [ClassicFlow](../app/robot_agent/presence.py#L96) | One outstanding job, completion/error and interruption handling |
| Reach a person, hold or inspect arrival | [RobotMission.find](../native/visitor_assistant_demo/robot_mission.py#L283), `hold`, `outcome` and `proof` | Native navigation target and readiness result |
| Commit speech-dependent progress | [FastFlow.completed](../app/robot_agent/flow.py#L7) | Matching playback acknowledgement before advancing |

### Edit in this order

1. Write the new step as a transition contract: entry condition, target, permitted operation, success result and cancellation result. Decide whether it belongs to the conversation controller or only to the physical flow.
2. Implement the worker/bridge operation first if the step needs new work. Use the [worked operation example](#add-a-worker-operation) to understand the request/result boundary.
3. Connect the operation to the flow. Inspect the inherited [VisitorFlow.submit](../native/visitor_assistant_demo/robot_flow.py#L44), `completed` and `tick` before overriding them; `FastFlow` adds delivery rules on top of that machinery. Keep long inference outside the mission tick.
4. If a new step speaks, keep the proposed output in the existing outbox and advance after its matching acknowledgement. If it moves, use the native goal/mission interface and the existing lease path. A new fixed-location visit needs its own validated goal operation; `find(person)` expects a person, not an arbitrary coordinate.
5. Add fixture cases for success, pending worker, target loss, stale completion after cancellation, interrupted speech and repeated input. Use [app/tests/test_robot_flow.py](../app/tests/test_robot_flow.py) for orchestration and [app/tests/test_robot_delivery_context.py](../app/tests/test_robot_delivery_context.py) for the delivery boundary.

### A concrete design exercise

For an optional visit to an information point before returning to the visitor, specify the new states before writing a branch:

| Proposed step | Required input | Advance when | Failure behavior to implement |
| --- | --- | --- | --- |
| Accept optional visit | Explicit authorized task and validated point | The announcement, if any, is acknowledged | Keep the original task when declined/cancelled |
| Reach information point | Point in the native frame, allowed bounds and current session | Native arrival result for that goal | Hold and report/recover; ignore an old goal’s result |
| Return to visitor | Original visitor binding and saved reply | Reacquisition plus normal delivery acknowledgement | Use existing visitor-loss recovery |

This is an extension design, not an implemented mission mode. The table makes clear why a new sentence in the prompt cannot add the behavior by itself.

```bash
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_robot_flow.py'
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_robot_bridge.py'
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_robot_delivery_context.py'
```

### Check the result

Record the transition sequence, session/task identity and the completion event that permits each next step. Run stationary dialogue first, then the target navigation checks and a controlled physical trial. [Mission internals](modules/mission.md) explain the inherited flow, retired jobs and presence windows.

## Change navigation and following

**Change type:** launch configuration for distance, native configuration for room/speed, source code for a new following policy.

| Goal | Actual edit path |
| --- | --- |
| Change normal following distance | `-Distance` in [app/robot_console.ps1](../app/robot_console.ps1) → argument in [app/robot_remote.sh](../app/robot_remote.sh) → `--distance` in [app/robot_main.py](../app/robot_main.py) → [FollowGeometry](../native/src/go1_navigation/scripts/follower_core.py#L151) |
| Change room or speed configuration | [native/src/go1_navigation/config/navigation.yaml](../native/src/go1_navigation/config/navigation.yaml); read its consumers and rebuild generated native outputs |
| Change approach/replanning geometry | `FollowGeometry.update`, [native/src/go1_navigation/scripts/follow_routes.py](../native/src/go1_navigation/scripts/follow_routes.py) and the continuous-goal consumers |
| Change search after target loss | [native/src/go1_navigation/scripts/search_map.py](../native/src/go1_navigation/scripts/search_map.py) and [native/src/go1_navigation/scripts/search_runtime.py](../native/src/go1_navigation/scripts/search_runtime.py) |
| Change command permissions or freshness | [native/src/go1_navigation/scripts/lease_bridge.py](../native/src/go1_navigation/scripts/lease_bridge.py) and [native/src/go1_navigation/src/go1_driver.cpp](../native/src/go1_navigation/src/go1_driver.cpp); use [driver internals](modules/driver.md) |

### Edit in this order

1. For ordinary spacing, use the existing launch option first. The integrated default is 2.0 m and the allowed range is 1.2–3.0 m. Distance is not a key in `navigation.yaml`.
2. For room limits, preserve the documented frame: +X is initial forward and +Y is left. The `boundary` and `soft_boundary` lists are `[xmin, xmax, ymin, ymax]`. Revisit footprint and valid-goal assumptions when changing the area.
3. For an algorithm change, add a host geometry/route case before integration. Use [native/tests/test_follower.py](../native/tests/test_follower.py), [native/tests/test_follow_routes.py](../native/tests/test_follow_routes.py) and [native/tests/test_frames.py](../native/tests/test_frames.py) as starting points.
4. Rebuild/check the native target outputs after changes, then evaluate approach, hold, target loss, boundary behavior and operator interruption on the actual platform.

```bash
.venv/bin/python native/tools/test_offline.py
```

### Check the result

Inspect the selected goal, frame, target observation and motion hold reason together. A new distance should change approach geometry without bypassing freshness or permission gates. A path-planning success does not by itself show that the driver accepted a command.

## Replace an identity model

**Change type:** model and stored-data compatibility. Matching embedding dimensions alone is insufficient.

### Edit in this order

1. Define the input and output contract: image color order, resize/crop, normalization, tensor names, embedding size and output normalization. Read [native/src/go1_navigation/scripts/gpu_embeddings.py](../native/src/go1_navigation/scripts/gpu_embeddings.py) and [native/src/go1_navigation/scripts/trt_engine.py](../native/src/go1_navigation/scripts/trt_engine.py).
2. Update asset preparation and numerical reference checks in [native/tools/setup_people_gpu.py](../native/tools/setup_people_gpu.py) together with the backend. Keep model provenance and hashes in the model metadata; see [model assets](models.md).
3. Update [model_key](../native/src/go1_navigation/scripts/recognition_profile.py#L34) and relevant policy metadata so incompatible vectors cannot be treated as the old model. Recalibrate comparison thresholds on representative images rather than inheriting them solely because the vector size matches.
4. Preserve capture association in [native/src/go1_navigation/scripts/embedding_worker.py](../native/src/go1_navigation/scripts/embedding_worker.py). Better embeddings do not remove the need to match images, capture times, body boxes and face ownership.
5. Build/reference-check engines on the Jetson, recreate incompatible galleries through enrollment, and reassess live recognition and latency.

```bash
.venv/bin/python native/tools/test_offline.py
PYTHONPATH=native .venv/bin/python -m unittest discover -s native/supervisor_enrollment/tests
```

### Check the result

Old incompatible records should be rejected, new captures should report the new model identity, and body-only/face-assisted cases should follow their declared policy. The [perception module](modules/perception.md) identifies the capture and gallery checks separately from model quality.

## Add a worker operation

**Change type:** a new explicit operation. Start with a small read-only extension to learn the full path before adding an operation with physical effects.

### Worked example: inspect committed conversation state

Suppose an operator view needs the current committed phase and whether speech is queued. Add a proposed operation named `diagnostic_summary`; it is not present in the bundled runtime. The example reads the controller directly because `Bridge.response()` can project a next phase from the outbox and also persists/logs state.

In [Bridge.operation](../app/robot_agent/service.py#L452), insert this branch after `op = req['op']` and before the existing operation branches:

```python
        if op == 'diagnostic_summary':
            self.check_session(req)
            return {
                'session_id': self.c.session['id'],
                'phase': self.c.phase,
                'has_pending_speech': self.c.outbox is not None,
            }
```

The owning caller already has a `MissionClient` and the accepted session ID. Its call is:

```python
result = client.call(
    'diagnostic_summary', timeout=3, session_id=session_id
)
```

This is a caller fragment, not a standalone script: `client` and `session_id` belong to the existing encounter. `MissionClient.call` forwards the operation to the dialogue worker. [ResidentClient.call](../native/visitor_assistant_demo/resident_client.py#L64) adds/correlates `request_id`; [app/robot_worker.py](../app/robot_worker.py) wraps the returned dict in the existing `ok`/`request_id`/`data` response. Do not manually print a second JSON envelope inside the bridge.

Add this method inside the existing `BridgeTests` class in [app/tests/test_robot_bridge.py](../app/tests/test_robot_bridge.py). That file already imports `copy`, `PhysicalError` and the test fixtures:

```python
    async def test_diagnostic_summary_is_read_only_and_session_bound(self):
        self.b.c.queue('Still waiting to be heard.', 'ANSWER', 'VISITOR')
        before = copy.deepcopy(self.b.c.data)
        result = await self.b.operation({
            'op': 'diagnostic_summary',
            'session_id': self.b.c.session['id'],
        })
        self.assertEqual(result['phase'], before['phase'])
        self.assertTrue(result['has_pending_speech'])
        self.assertEqual(self.b.c.data, before)
        with self.assertRaises(PhysicalError):
            await self.b.operation({
                'op': 'diagnostic_summary', 'session_id': 'old-session'
            })
        self.assertEqual(self.b.c.data, before)
```

```bash
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_robot_bridge.py'
```

### Extend beyond the example

For real work, specify the input fields, result, maximum duration, completed-error response and cancellation behavior. Schedule slow operations through the existing flow/future path; do not put a blocking `client.call` directly in a ROS tick. Add tests for timeout and late/mismatched results as well as success. [app/tests/test_audio_runtime.py](../app/tests/test_audio_runtime.py) covers resident speech behavior; [native/tests/test_worker_shutdown.py](../native/tests/test_worker_shutdown.py) covers worker cleanup.

Choose the right protocol. The text-retrieval worker uses `id`/`op`, the resident worker uses `request_id`/`op`, and Ollama uses local HTTP streaming. [Worker internals](modules/workers.md) describe these separate boundaries.

### Check the result

The example should return the committed phase, retain the pending outbox unchanged and reject an old session. For a new action, also verify its state/identity preconditions and exactly when its result is considered delivered; the diagnostic example does not authorize motion or speech.

## Change persisted state

**Change type:** data contract. Choose the owning record before adding a field.

| Field belongs to | Start here | Update with it |
| --- | --- | --- |
| Dialogue context or a request | [new_session](../app/fast_agent/state.py#L9) and the engine/request constructors | Copy/normalize/reset paths and record consumers |
| Delivered conversation or pending speech | [Controller.__init__](../app/audio_agent/controller.py#L17), `validate`, `save` and `resume_role_check` | Load/resume paths in [app/audio_cli.py](../app/audio_cli.py) and bridge persistence |
| Enrollment or appearance binding | [native/supervisor_enrollment/core.py](../native/supervisor_enrollment/core.py) and [native/visitor_assistant_demo/roster.py](../native/visitor_assistant_demo/roster.py) | Confirmation, schema/model checks and atomic writes |
| Regenerable cache | Corpus/encoder or recognition model owner | Signature validation and rebuild behavior |

### Edit in this order

1. Define whether the field is required, its default, who may change it and whether it survives a new encounter. An event-log field and a durable decision field have different consequences.
2. Add it to the owner, every serializer/loader and each consumer. If old snapshots omit it, explicitly supply a compatible default or reject/migrate the old version. `Controller.validate` currently requires version 1; changing a version number requires a real read/migration policy.
3. Test new, old, incomplete and malformed records. Restart with pending speech and verify it does not become delivered merely because it loaded successfully.
4. Keep physical revalidation on resume. A saved session or gallery does not prove the person is still present.

```bash
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_audio_handoff.py'
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_robot_delivery_context.py'
```

### Check the result

Round-trip a snapshot through save/load and compare the meaningful fields. Test the declared compatibility behavior with an older snapshot. [State ownership](modules/state.md#state-ownership-and-lifetime) shows what can be regenerated and what must be preserved.

## Change dependencies or deployment paths

**Change type:** environment and launch integration. A source checkout can move freely; the installed runtime still uses explicit paths.

### Edit in this order

1. Put a new dependency in the environment that actually imports it. Review [scripts/setup.py](../scripts/setup.py), `requirements/` and the [requirements document](requirements.md); ROS, dialogue, audio and people inference are separate environments.
2. Extend [scripts/doctor.py](../scripts/doctor.py) with a readiness check appropriate to the dependency. An import check and successful GPU inference establish different things.
3. For a deployment relocation, update `LAYOUT`/`ENVS` in [scripts/common.py](../scripts/common.py) and trace the actual launchers: `run.sh`, `robot_remote.sh`, `robot_console.ps1`, native environment scripts and `settings.json`’s `audio_root`. Changing `common.py` alone does not rewrite hardcoded launch paths.
4. For new model assets, record provenance, hashes, preparation and target validation alongside [scripts/models.py](../scripts/models.py) and the asset manifests. Keep model preparation separate from runtime startup.
5. Validate a fresh staged install. The installer’s `--resume` applies only to the installation it owns; it is not an update mechanism for an occupied working deployment.

```bash
rg -n '/mnt/nvme|GO1_FAST_PYTHON|audio_root' scripts app native shared_audio
.venv/bin/python -m unittest discover -s tests -p 'test_packaging_tools.py'
.venv/bin/python -m unittest discover -s tests -p 'test_runtime_contracts.py'
```

### Check the result

Verify interpreter paths and imports through the real launcher, then the target diagnostic/inference check. Keep [check_destinations](../scripts/setup.py#L21) and its non-overwriting behavior intact. [Installation tooling](modules/setup.md) explains staging ownership and build evidence.

## Verify and prepare a change

First run the targeted checks for the guide you followed, inspect the diff and exercise its live acceptance case. Then update the source fingerprints and generated documentation:

```bash
python3 scripts/update_checksums.py
.venv/bin/python scripts/test.py --with-native
python3 scripts/build_reference.py
python3 scripts/build_guide.py
python3 scripts/verify_source.py
```

The native host suite requires Bash and g++. Run the full suite for runtime changes and the documentation checks for guide changes. Source fingerprints identify the files used by the installation and native build checks.

| Changed area | Target follow-through |
| --- | --- |
| KB content or encoder | Validate the staged corpus and rebuild/check the matching index |
| Prompt, dialogue or worker protocol | Start a fresh worker/session and repeat the targeted text cases |
| Audio | Stationary capture, confirmation and interruption checks |
| Identity model/gallery | Target engine/reference checks and compatible enrollment |
| Native source or configuration | Run `native/tools/build.sh` on the Jetson; then ROS/readiness and controlled physical checks |

For an existing robot, stop the relevant runtime, keep a restorable copy of the installed source and durable data, and stage only reviewed changes into the mapped component locations. Inspect local differences first. Do not replace identity galleries, sessions or logs with empty repository folders. This repository has no general in-place migration command: plan any data/schema transition explicitly and retain the prior source/assets for rollback.

When reporting a change, include the original input, expected result, edited files and test results. Host tests exercise software with controlled inputs. Check model inference and device integration on the Jetson, then verify the affected interaction on the robot. Record these results separately so another contributor can reproduce them.

## Maintain the documentation

Edit Markdown pages and `docs/modules.json`. The architecture definitions live in `docs/architecture.json`; the builder checks that their Mermaid text matches the Markdown and renders their interactive SVG views. Presentation code lives in `docs/ui/`. Keep each module’s Modify section linked to its relevant guide here.

The Common changes table drives the interactive change finder. Keep its four columns and valid section links when adding a guide. It remains an ordinary table on GitHub. Function links such as `engine.py#L1307` open the line in the offline explorer; update them when implementing code moves. The optional `tests` lists in `docs/modules.json` assign linked regression files to their owning module in the source explorer.

```bash
python3 scripts/build_reference.py
python3 scripts/build_guide.py
node tests/check_guide.cjs
```

The optional UI check needs Node.js with jsdom 26 available on its module path. Check narrow layouts and diagrams in a real browser as well. A new module also needs an entry in `docs/modules.json`, an explanatory page and appropriate ownership in the source catalog.
