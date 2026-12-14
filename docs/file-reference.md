# File-by-file reference

Browse runtime code, configuration and support tools by module. Each entry links to its source; the interactive guide also provides a searchable source explorer. Tests are separate under app/tests, native/tests and native/supervisor_enrollment/tests. Third-party hand-model code remains under native/visitor_assistant_demo/vendor with its notices.

## Dialogue engine

[Module documentation](modules/dialogue.md)

| File | Purpose | Start with |
| --- | --- | --- |
| [app/fast_agent/__init__.py](../app/fast_agent/__init__.py) | Text dialogue, evidence retrieval and consent-bound supervisor requests. | Entry point / declarations |
| [app/fast_agent/context.py](../app/fast_agent/context.py) | Bind context IDs to source-owned text; never rewrite a visitor's question. | `choices`, `bind`, `request_question` |
| [app/fast_agent/controls.py](../app/fast_agent/controls.py) | Small, auditable control grammar around the fallible turn interpreter. | `clean`, `person_pattern`, `recipient`, `referring`, `strip_lead` |
| [app/fast_agent/engine.py](../app/fast_agent/engine.py) | Resolve references before retrieval; compose answer and handoff together. | `Turn`, `Engine`, `Engine.budget`, `Engine.resolve`, `Engine.read` |
| [app/fast_agent/model.py](../app/fast_agent/model.py) | One local Ollama model, one attempt per call, cancellable bounded transport. | `GenerationError`, `Model`, `Model.request`, `Model.check`, `Model.generate` |
| [app/fast_agent/parts.py](../app/fast_agent/parts.py) | Structural attribution. Source IDs establish integrity, not semantic truth. | `decode_part`, `validate_part`, `render`, `usable_parts`, `recover_usable_parts` |
| [app/fast_agent/prompts.py](../app/fast_agent/prompts.py) | Semantic controls and evidence-aware answers; no scope gate or judge loop. | `reference_schema`, `actions`, `contact_schema`, `answer_schema`, `with_schema` |

## Knowledge and retrieval

[Module documentation](modules/knowledge.md)

| File | Purpose | Start with |
| --- | --- | --- |
| [app/contacts.yaml](../app/contacts.yaml) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/fast_agent/corpus.py](../app/fast_agent/corpus.py) | Markdown documents are the source of truth. This module has no visitor questions or project names. | `UniqueKeyLoader`, `_unique_mapping`, `digest`, `tokens`, `shorttext` |
| [app/fast_agent/knowledge.py](../app/fast_agent/knowledge.py) | Actual words -> frozen dense/lexical search -> passages with provenance. | `Knowledge`, `Knowledge.start`, `Knowledge.entities`, `Knowledge.search`, `Knowledge.handoff_choices` |
| [app/fast_agent/retrieval.py](../app/fast_agent/retrieval.py) | Private document search using existing frozen CUDA models; no audio code. | `TextWorker`, `TextWorker.call`, `TextWorker.close`, `Retrieval`, `Retrieval.budget` |
| [app/knowledge/lab/aivault_overview.md](../app/knowledge/lab/aivault_overview.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/lab/fallah_research.md](../app/knowledge/lab/fallah_research.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/lab/lab_overview.md](../app/knowledge/lab/lab_overview.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/lab/research-overview.md](../app/knowledge/lab/research-overview.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/operations/lab-administration.md](../app/knowledge/operations/lab-administration.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/adaptive_content.md](../app/knowledge/papers/adaptive_content.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/altruistic_a2c.md](../app/knowledge/papers/altruistic_a2c.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/arash_dissertation.md](../app/knowledge/papers/arash_dissertation.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/bandwidth_adaptive.md](../app/knowledge/papers/bandwidth_adaptive.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/caa_gmm.md](../app/knowledge/papers/caa_gmm.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/channel_occupancy.md](../app/knowledge/papers/channel_occupancy.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/congestion_fairness.md](../app/knowledge/papers/congestion_fairness.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/control_centric.md](../app/knowledge/papers/control_centric.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/convoynext.md](../app/knowledge/papers/convoynext.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/cv2x_power.md](../app/knowledge/papers/cv2x_power.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/cv2x_scalability.md](../app/knowledge/papers/cv2x_scalability.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/cv2x_spatiotemporal.md](../app/knowledge/papers/cv2x_spatiotemporal.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/dfs_volumetric.md](../app/knowledge/papers/dfs_volumetric.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/dom_architecture.md](../app/knowledge/papers/dom_architecture.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/error_driven.md](../app/knowledge/papers/error_driven.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/fscod.md](../app/knowledge/papers/fscod.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/hd_maps.md](../app/knowledge/papers/hd_maps.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/hybrid_gp_architecture.md](../app/knowledge/papers/hybrid_gp_architecture.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/iot_trust.md](../app/knowledge/papers/iot_trust.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/llm_security.md](../app/knowledge/papers/llm_security.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/markov_links.md](../app/knowledge/papers/markov_links.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/mpc_loss.md](../app/knowledge/papers/mpc_loss.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/platoon_network.md](../app/knowledge/papers/platoon_network.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/polycode.md](../app/knowledge/papers/polycode.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/prediction_altruism.md](../app/knowledge/papers/prediction_altruism.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/prediction_context.md](../app/knowledge/papers/prediction_context.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/prediction_gp.md](../app/knowledge/papers/prediction_gp.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/restricted_latent.md](../app/knowledge/papers/restricted_latent.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/robustness_marl.md](../app/knowledge/papers/robustness_marl.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/small_scale_robot.md](../app/knowledge/papers/small_scale_robot.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/social_altruism.md](../app/knowledge/papers/social_altruism.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/v2i_transactions.md](../app/knowledge/papers/v2i_transactions.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/papers/weather_adaptation.md](../app/knowledge/papers/weather_adaptation.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/people/arash-raftari.md](../app/knowledge/people/arash-raftari.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/projects/dynamic-object-maps.md](../app/knowledge/projects/dynamic-object-maps.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/projects/go1-visitor-assistant.md](../app/knowledge/projects/go1-visitor-assistant.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/knowledge/projects/lunabotics.md](../app/knowledge/projects/lunabotics.md) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/tools/text_worker.py](../app/tools/text_worker.py) | Read existing frozen ONNX models; write only this package's private index. | `main` |
| [shared_audio/visitor_assistant/models.py](../shared_audio/visitor_assistant/models.py) | Local CUDA ONNX encoder and reranker; no downloads or package changes at runtime. | `OnnxTextModel`, `OnnxTextModel.run`, `OnnxTextModel.encode`, `OnnxTextModel.score` |
| [scripts/kb.py](../scripts/kb.py) | Validate the real Markdown corpus or inspect lexical evidence without a model. | `main` |
| [examples/knowledge/new-project.md](../examples/knowledge/new-project.md) | Configuration or support file; see the linked project module. | Entry point / declarations |

## Supervisor consultation

[Module documentation](modules/consultation.md)

| File | Purpose | Start with |
| --- | --- | --- |
| [app/audio_agent/controller.py](../app/audio_agent/controller.py) | Durable audio handoff state. No microphone, model, ROS or robot commands here. | `Controller`, `Controller.session`, `Controller.phase`, `Controller.outbox`, `Controller.validate` |
| [app/fast_agent/consultation.py](../app/fast_agent/consultation.py) | Bind a human consultation to visitor words, independently of answer prose. | `normalized_topic`, `documented_contact`, `submitted_followup`, `declined_followup`, `recorded_followup` |
| [app/fast_agent/state.py](../app/fast_agent/state.py) | Delivered dialogue and consultation records; no generated topic summaries. | `new_session`, `save`, `reset_topic`, `depart`, `reply` |

## Speech and audio

[Module documentation](modules/audio.md)

| File | Purpose | Start with |
| --- | --- | --- |
| [app/audio_agent/__init__.py](../app/audio_agent/__init__.py) | Stationary speech transport and delivery-confirmed conversation state. | Entry point / declarations |
| [app/audio_agent/app.py](../app/audio_agent/app.py) | Responsive terminal operator controls around a single half-duplex audio job. | `AudioApp`, `AudioApp.persist`, `AudioApp.status`, `AudioApp.show_phase`, `AudioApp.launch` |
| [app/audio_agent/client.py](../app/audio_agent/client.py) | One cancellable speech subprocess, isolated from the language-model process. | `AudioError`, `AudioClient`, `AudioClient.start`, `AudioClient.request`, `AudioClient.close` |
| [app/audio_agent/dialogue.py](../app/audio_agent/dialogue.py) | Transport adapter for the dialogue engine, without changing its graph. | `AudioModel`, `AudioModel.generate`, `AudioEngine`, `AudioEngine.submit`, `AudioEngine.finalize` |
| [app/tools/audio_worker.py](../app/tools/audio_worker.py) | Reuse installed EMEET recovery, Whisper and Piper. No legacy dialogue worker. | `compatible`, `CancelFlags`, `CancelFlags.exists`, `Worker`, `Worker.operation` |
| [native/supervisor_enrollment/audio_worker.py](../native/supervisor_enrollment/audio_worker.py) | Resident speech subprocess in the existing visitor-assistant environment. | `audio_settings`, `Speech`, `Speech.synthesize`, `Speech.say`, `Speech.listen` |
| [native/visitor_assistant_demo/audio_identity.py](../native/visitor_assistant_demo/audio_identity.py) | Match the selected EMEET microphone/speaker by serial and owner. | `stamp`, `read_small`, `rows`, `serial_matches`, `summarize` |
| [native/visitor_assistant_demo/audio_output.py](../native/visitor_assistant_demo/audio_output.py) | Explicit, bounded PulseAudio output shared by stationary and robot speech. | `emit`, `command`, `text_rows`, `pulse_rows`, `volume` |
| [native/visitor_assistant_demo/audio_recovery.py](../native/visitor_assistant_demo/audio_recovery.py) | Bounded recovery of one configured PulseAudio device; no global audio reset. | `RecoveryCanceled`, `device_part`, `card_rows`, `profiles`, `choose_profile` |
| [native/visitor_assistant_demo/conversation_audio.py](../native/visitor_assistant_demo/conversation_audio.py) | Visitor-only endpoint recorder; reuse the installed mic selection and ASR. | `Endpoint`, `Endpoint.feed`, `Endpoint.diagnostics`, `ConversationMicrophone`, `ConversationMicrophone.configure` |
| [native/visitor_assistant_demo/duplex_recovery.py](../native/visitor_assistant_demo/duplex_recovery.py) | Trial recovery for one serial-identified EMEET; no global audio restart. | `RecoveryCanceled`, `command`, `module_rows`, `module_plan`, `duplex_profile` |
| [native/visitor_assistant_demo/physical_audio.py](../native/visitor_assistant_demo/physical_audio.py) | Shared serial-bound duplex recovery; optional physical cancellation gate. | `PhysicalBackend`, `PhysicalBackend.cancel_requested`, `PhysicalBackend.profile`, `PhysicalBackend.unload`, `prepare` |
| [native/visitor_assistant_demo/stationary.py](../native/visitor_assistant_demo/stationary.py) | Shared text preparation for microphone turns and spoken output. | `normalize_question`, `speech_chunks` |
| [native/visitor_assistant_demo/turn_audio.py](../native/visitor_assistant_demo/turn_audio.py) | Device readiness and saved-output bookkeeping; no dialogue or navigation. | `remaining_speech`, `microphone`, `health`, `wait_ready` |
| [shared_audio/audio/__init__.py](../shared_audio/audio/__init__.py) | PulseAudio capture and playback primitives used by the speech worker. | Entry point / declarations |
| [shared_audio/audio/live_audio.py](../shared_audio/audio/live_audio.py) | Select PulseAudio devices, detect utterance boundaries and record PCM audio. | `_pactl_lines`, `choose_pulse_device`, `audio_report`, `play_wav`, `LiveMicrophone` |
| [shared_audio/config/__init__.py](../shared_audio/config/__init__.py) | Settings for the shared audio installation. | Entry point / declarations |
| [shared_audio/config/settings.py](../shared_audio/config/settings.py) | Read audio YAML once per worker and resolve project-relative runtime paths. | `get`, `project_path`, `ensure_runtime_dirs` |
| [shared_audio/config/system.yaml](../shared_audio/config/system.yaml) | Microphone capture and playback only. Motion settings live in native/config/. | Entry point / declarations |
| [shared_audio/config/visitor_assistant.json](../shared_audio/config/visitor_assistant.json) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [shared_audio/conversation/__init__.py](../shared_audio/conversation/__init__.py) | Shared default voice location; dialogue policy lives in app/fast_agent. | Entry point / declarations |
| [shared_audio/conversation/robot_tts.py](../shared_audio/conversation/robot_tts.py) | Default Piper voice location shared with the enrollment speech worker. | Entry point / declarations |
| [shared_audio/scripts/50_demo_env.sh](../shared_audio/scripts/50_demo_env.sh) | Source only. One consistent environment for every new demo process/client. | Entry point / declarations |
| [shared_audio/visitor_assistant/__init__.py](../shared_audio/visitor_assistant/__init__.py) | Local, training-free lab visitor assistant; never issues motion commands. | Entry point / declarations |
| [shared_audio/visitor_assistant/defaults.json](../shared_audio/visitor_assistant/defaults.json) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [shared_audio/visitor_assistant/settings.py](../shared_audio/visitor_assistant/settings.py) | Load the three settings consumed by shared speech and text workers. | `load_settings` |

## Robot mission

[Module documentation](modules/mission.md)

| File | Purpose | Start with |
| --- | --- | --- |
| [app/robot_agent/dialogue.py](../app/robot_agent/dialogue.py) | Dialogue graph; physical delivery changes only the transport wording. | `RobotModel`, `RobotModel.generate`, `RobotEngine`, `RobotEngine.submit` |
| [app/robot_agent/flow.py](../app/robot_agent/flow.py) | Nonblocking mission flow, with audio delivery receipts and visitor departure. | `FastFlow`, `FastFlow.completed`, `FastFlow.audio_wait`, `FastFlow.audio_tick` |
| [app/robot_agent/presence.py](../app/robot_agent/presence.py) | Visitor lifecycle only. Navigation/driver and visual handoff authorization stay with PeopleMission. | `frame_sample`, `observation`, `LossWindow`, `LossWindow.reset`, `LossWindow.update` |
| [app/robot_agent/service.py](../app/robot_agent/service.py) | Physical identity + dialogue/audio controller. No motion calls here. | `PhysicalError`, `RobotController`, `RobotController.staff_arrived`, `Bridge`, `Bridge.persist` |
| [app/robot_main.py](../app/robot_main.py) | Launch dialogue over the Go1 navigator. | `make_node`, `main` |
| [native/visitor_assistant_demo/__init__.py](../native/visitor_assistant_demo/__init__.py) | Shared physical interaction helpers: gestures, identity proofs, roster and speech. | Entry point / declarations |
| [native/visitor_assistant_demo/inference_profile.py](../native/visitor_assistant_demo/inference_profile.py) | Extract reported language-model latency for mission diagnostic events. | `model_timing` |
| [native/visitor_assistant_demo/robot_dialogue.py](../native/visitor_assistant_demo/robot_dialogue.py) | Validate visual identity before a physical conversation handoff. | `validate_proof` |
| [native/visitor_assistant_demo/robot_flow.py](../native/visitor_assistant_demo/robot_flow.py) | One visitor session and one outstanding worker job. Navigation never waits on ASR/LLM. | `VisitorFlow`, `VisitorFlow.emit`, `VisitorFlow.submit`, `VisitorFlow.physical`, `VisitorFlow.idle` |
| [native/visitor_assistant_demo/robot_mission.py](../native/visitor_assistant_demo/robot_mission.py) | Visitor adapter over the installed PeopleMission. Existing navigation owns all movement. | `stamp_ns`, `RequestIntent`, `RequestIntent.wait`, `RequestIntent.request`, `RequestLock` |

## Gesture requests

[Module documentation](modules/gestures.md)

| File | Purpose | Start with |
| --- | --- | --- |
| [app/vision_worker.py](../app/vision_worker.py) | Dedicated CUDA gesture worker: no dialogue, ASR, TTS, or identity model imports. | `main` |
| [native/visitor_assistant_demo/gesture_binding.py](../native/visitor_assistant_demo/gesture_binding.py) | Bind a gesture to one uninterrupted body-track episode, never just an ID. | `TrackEpisodes`, `TrackEpisodes.update`, `TrackEpisodes.matches`, `scene_people`, `handoff_matches` |
| [native/visitor_assistant_demo/gesture_model.py](../native/visitor_assistant_demo/gesture_model.py) | OpenCV Zoo geometry with existing ONNX Runtime CUDA inference. | `OrtNetwork`, `OrtNetwork.setPreferableBackend`, `OrtNetwork.setPreferableTarget`, `OrtNetwork.setInput`, `OrtNetwork.getUnconnectedOutLayersNames` |
| [native/visitor_assistant_demo/gesture_models/manifest.json](../native/visitor_assistant_demo/gesture_models/manifest.json) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [native/visitor_assistant_demo/gesture_policy.py](../native/visitor_assistant_demo/gesture_policy.py) | Capture-time hand admission. No ROS, images, identity inference or motion. | `distance`, `straight`, `open_hand`, `owner`, `GestureHistory` |
| [native/visitor_assistant_demo/gesture_range.py](../native/visitor_assistant_demo/gesture_range.py) | Native-resolution palm/wave detector, shared by stationary and robot runs. | `hand_search_regions`, `raised_hand_owner`, `StableGestureHistory`, `StableGestureHistory.update`, `RangeGestureDetector` |
| [native/visitor_assistant_demo/gesture_search.py](../native/visitor_assistant_demo/gesture_search.py) | Forward-focused gesture waiting through the installed guarded search actions. | `GestureSearchPattern`, `GestureSearchPattern.restart`, `GestureSearchPattern.finished`, `center_viewpoint`, `GestureSearchNavigator` |
| [native/visitor_assistant_demo/requests.py](../native/visitor_assistant_demo/requests.py) | Admission and inference policy; a hand detector must supply confirmed events. | `RequestGate`, `RequestGate.select`, `RequestGate.finish`, `embedding_policy` |
| [native/visitor_assistant_demo/stationary_gesture_test.py](../native/visitor_assistant_demo/stationary_gesture_test.py) | Camera-only palm/wave test using the gesture detection pipeline. | `stamp_ns`, `emit`, `parameter_scale`, `ZedParameterProbe`, `ZedParameterProbe.poll` |
| [native/visitor_assistant_demo/zed_parameters.py](../native/visitor_assistant_demo/zed_parameters.py) | Readiness and verified SDK-box scaling for both camera modes. | `parameter_scale`, `ZedParameterProbe`, `ZedParameterProbe.poll`, `ZedParameterProbe.close` |

## People and identity

[Module documentation](modules/perception.md)

| File | Purpose | Start with |
| --- | --- | --- |
| [native/src/go1_navigation/scripts/appearance_memory.py](../native/src/go1_navigation/scripts/appearance_memory.py) | Short-lived, track-scoped feature history. No images, ROS or motion calls. | `AppearanceMemory`, `AppearanceMemory.reset`, `AppearanceMemory.observe`, `AppearanceMemory.add`, `AppearanceMemory.needs_learning` |
| [native/src/go1_navigation/scripts/capture_pose.py](../native/src/go1_navigation/scripts/capture_pose.py) | Exact accepted camera poses; no ROS imports, interpolation or time rewriting. | `stamp_ns`, `AcceptedCameraPoses`, `AcceptedCameraPoses.add`, `AcceptedCameraPoses.get` |
| [native/src/go1_navigation/scripts/embedding_geometry.py](../native/src/go1_navigation/scripts/embedding_geometry.py) | Image association helpers. Optical coordinates: right, down, forward. | `camera_matrix`, `box_of`, `owners`, `project`, `validate_transform` |
| [native/src/go1_navigation/scripts/embedding_models.py](../native/src/go1_navigation/scripts/embedding_models.py) | OpenCV DNN CPU inference, isolated from navigation. Original integration. | `load_models`, `Models`, `Models.body`, `Models.faces`, `Models.faces_in_box` |
| [native/src/go1_navigation/scripts/embedding_worker.py](../native/src/go1_navigation/scripts/embedding_worker.py) | Read-only face/body worker. It has no motion publisher or robot SDK access. | `ns`, `Worker`, `Worker.load`, `Worker.unload`, `Worker.enable` |
| [native/src/go1_navigation/scripts/gpu_embeddings.py](../native/src/go1_navigation/scripts/gpu_embeddings.py) | OSNet + SCRFD + ArcFace inference; neural networks execute in TensorRT. | `similarity_transform`, `body_blob`, `decode_scrfd`, `GpuModels`, `GpuModels.forward` |
| [native/src/go1_navigation/scripts/model_lifecycle.py](../native/src/go1_navigation/scripts/model_lifecycle.py) | Serial model lifecycle policy. Actual CUDA load/close stays on one worker. | `ModelLifecycle`, `ModelLifecycle.request`, `ModelLifecycle.next_operation`, `ModelLifecycle.completed`, `ModelLifecycle.accepts_requests` |
| [native/src/go1_navigation/scripts/people_core.py](../native/src/go1_navigation/scripts/people_core.py) | Pure mission policy and embedding gallery. No ROS or movement interfaces. | `normalized`, `aggregate`, `stopped`, `VisitBook`, `VisitBook.eligible` |
| [native/src/go1_navigation/scripts/realsense_source.py](../native/src/go1_navigation/scripts/realsense_source.py) | One RealSense owner. Color/depth run independently of navigation callbacks. | `RealSenseSource`, `RealSenseSource.loop`, `RealSenseSource.nearest`, `RealSenseSource.close` |
| [native/src/go1_navigation/scripts/recognition_gallery.py](../native/src/go1_navigation/scripts/recognition_gallery.py) | Demo revisit suppression with separate model scores and bounded view banks. | `DeferredEnrollment`, `RecognitionGallery`, `RecognitionGallery.optional_face`, `RecognitionGallery.load`, `RecognitionGallery.persistent_supervisor` |
| [native/src/go1_navigation/scripts/recognition_profile.py](../native/src/go1_navigation/scripts/recognition_profile.py) | Embedding identity and demo policies; independent of ROS/GPU libraries. | `model_key`, `policy_for`, `gallery_for` |
| [native/src/go1_navigation/scripts/trt_engine.py](../native/src/go1_navigation/scripts/trt_engine.py) | TensorRT 10 named-tensor execution using the installed CUDA runtime. | `Cuda`, `Cuda.call`, `Engine`, `Engine.close` |
| [native/tools/check_people_gpu.py](../native/tools/check_people_gpu.py) | Actual GPU numerical/latency gate, read-only and no camera/motor nodes. | `verify` |
| [native/tools/setup_people_gpu.py](../native/tools/setup_people_gpu.py) | Build native Orin TensorRT engines and verify against pinned ONNX graphs. | `sha`, `write_json`, `download`, `build_model`, `main` |
| [native/tools/setup_people_gpu.sh](../native/tools/setup_people_gpu.sh) | CPU ORT is only the install-time numerical reference. Live inference is TRT. | Entry point / declarations |

## Enrollment and roster

[Module documentation](modules/enrollment.md)

| File | Purpose | Start with |
| --- | --- | --- |
| [native/src/go1_navigation/scripts/people_directory.py](../native/src/go1_navigation/scripts/people_directory.py) | Stable role/name labels and transient location hints, separate from vectors. | `PeopleDirectory`, `PeopleDirectory.label`, `PeopleDirectory.seen`, `PeopleDirectory.snapshot` |
| [native/supervisor_enrollment/capture_ros.py](../native/supervisor_enrollment/capture_ros.py) | Read-only ROS capture client. Publishes embedding requests, never motion. | `stamp_ns`, `stationary_status`, `CaptureNode`, `CaptureNode.info_message`, `CaptureNode.json_message` |
| [native/supervisor_enrollment/core.py](../native/supervisor_enrollment/core.py) | Name-only enrollment policies and transactional persistence. No ROS/audio imports. | `atomic_json`, `read_json`, `clean_name`, `name_key`, `spelling` |
| [native/supervisor_enrollment/enroll.py](../native/supervisor_enrollment/enroll.py) | Separate stationary voice enrollment, run before the main people console. | `ExclusiveEnrollment`, `ExclusiveEnrollment.close`, `TextVoice`, `TextVoice.say`, `TextVoice.listen` |
| [native/supervisor_enrollment/enrollment_zed_scale.py](../native/supervisor_enrollment/enrollment_zed_scale.py) | Read-only ZED scale discovery for standalone supervisor enrollment. | `ZedScaleProbe`, `ZedScaleProbe.close`, `ZedScaleProbe.retry`, `ZedScaleProbe.poll` |
| [native/supervisor_enrollment/run_enrollment.sh](../native/supervisor_enrollment/run_enrollment.sh) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [native/supervisor_enrollment/voice_client.py](../native/supervisor_enrollment/voice_client.py) | Bounded subprocess RPC and guided name/pose dialogue. No ROS/motor interface. | `stop_child`, `Voice`, `Voice.reader`, `Voice.call`, `Voice.say` |
| [native/visitor_assistant_demo/cli.py](../native/visitor_assistant_demo/cli.py) | Manage enrolled supervisor names and availability; no model loading or motion. | `parser`, `main` |
| [native/visitor_assistant_demo/roster.py](../native/visitor_assistant_demo/roster.py) | Reuse enrollment identities and live presence; expertise lives only in the KB. | `canonical`, `resolve_ids`, `supervisor_rows`, `runtime_snapshot`, `initialize_names` |
| [native/visitor_assistant_demo/settings.json](../native/visitor_assistant_demo/settings.json) | Configuration or support file; see the linked project module. | Entry point / declarations |

## Navigation and following

[Module documentation](modules/navigation.md)

| File | Purpose | Start with |
| --- | --- | --- |
| [native/src/go1_navigation/launch/camera.launch.py](../native/src/go1_navigation/launch/camera.launch.py) | Camera-only launch; mount measured at stereo lens midpoint. No Unitree. | `matrix`, `rpy_from_matrix`, `camera_link_from_lens_measurement`, `generate_launch_description` |
| [native/src/go1_navigation/launch/navigation.launch.py](../native/src/go1_navigation/launch/navigation.launch.py) | Compose the camera, Nav2, mapping and guarded Go1 driver for one managed run. | `generate_launch_description` |
| [native/src/go1_navigation/scripts/continuous_goal.py](../native/src/go1_navigation/scripts/continuous_goal.py) | One leased session. Latest goal wins; asynchronous planning and path following. | `ContinuousConsole`, `ContinuousConsole.map_received`, `ContinuousConsole.event`, `ContinuousConsole.set_goal`, `ContinuousConsole.pause_goal` |
| [native/src/go1_navigation/scripts/follow_routes.py](../native/src/go1_navigation/scripts/follow_routes.py) | Bounded follower viewpoints, evaluated in the existing CPU route worker. | `choose_follow`, `choose_rectangle_reposition` |
| [native/src/go1_navigation/scripts/follower_core.py](../native/src/go1_navigation/scripts/follower_core.py) | Small, ROS-independent target lock and follow geometry. No motor commands. | `wrap`, `track_id`, `TargetLock`, `TargetLock.reset`, `TargetLock.ingest` |
| [native/src/go1_navigation/scripts/human_follow.py](../native/src/go1_navigation/scripts/human_follow.py) | First-person follower using ZED tracks and the guarded navigation pipeline. | `stamp_ns`, `HumanFollower`, `HumanFollower.static_tf`, `HumanFollower.approve`, `HumanFollower.objects` |
| [native/src/go1_navigation/scripts/mask_model.py](../native/src/go1_navigation/scripts/mask_model.py) | Make/preview the head mask with additional upper/right motion margin. | `make_mask`, `main` |
| [native/src/go1_navigation/scripts/motion_response.py](../native/src/go1_navigation/scripts/motion_response.py) | Track observed displacement after a motion command and detect ineffective motion. | `RecoveryBudget`, `RecoveryBudget.failed`, `RecoveryBudget.progress`, `RecoveryBudget.settle`, `RecoveryBudget.refusal` |
| [native/src/go1_navigation/scripts/native_core.py](../native/src/go1_navigation/scripts/native_core.py) | Small coordinate utilities. ZED, not this module, estimates camera motion. | `planar`, `navigation_footprint`, `planar_twist`, `boundary_grid`, `advance_ok` |
| [native/src/go1_navigation/scripts/nav_common.py](../native/src/go1_navigation/scripts/nav_common.py) | Shared ROS namespace, configuration loading and coordinate helpers for navigation. | `stamp_s`, `config`, `json_safe`, `publish_json`, `Journal` |
| [native/src/go1_navigation/scripts/nav_geometry.py](../native/src/go1_navigation/scripts/nav_geometry.py) | Pure numerical helpers; coordinates are ROS x-forward, y-left, z-up. | `qmatrix`, `matrix`, `quaternion`, `yaw_matrix` |
| [native/src/go1_navigation/scripts/nav_start.py](../native/src/go1_navigation/scripts/nav_start.py) | Configure and activate Nav2 after the actual camera/body chain is ready. | `Start`, `Start.perception`, `Start.tick`, `main` |
| [native/src/go1_navigation/scripts/operator_goal.py](../native/src/go1_navigation/scripts/operator_goal.py) | Goal session controlled by fresh UDP heartbeats generated on the laptop. | `Console`, `Console.emit`, `Console.health_callback`, `Console.health_msg`, `Console.status` |
| [native/src/go1_navigation/scripts/people_control.py](../native/src/go1_navigation/scripts/people_control.py) | Small client for a running people session; the laptop lease stays required. | `main` |
| [native/src/go1_navigation/scripts/people_mission.py](../native/src/go1_navigation/scripts/people_mission.py) | Front-first search -> recognize/approach -> stopped capture/learning -> next. | `PeopleMission`, `PeopleMission.motion_sample`, `PeopleMission.embedding_status`, `PeopleMission.publish_permit`, `PeopleMission.model_tick` |
| [native/src/go1_navigation/scripts/people_policy.py](../native/src/go1_navigation/scripts/people_policy.py) | Mission intent, front-first search and speed limits, without ROS imports. | `load_policy`, `MissionIntent`, `MissionIntent.set`, `MissionIntent.reached`, `MissionIntent.status` |
| [native/src/go1_navigation/scripts/people_recovery.py](../native/src/go1_navigation/scripts/people_recovery.py) | Mission-level recovery using existing actions, map search and motion lease. | `PeopleRecovery`, `PeopleRecovery.begin`, `PeopleRecovery.tick`, `PeopleRecovery.search`, `PeopleRecovery.status` |
| [native/src/go1_navigation/scripts/route_choices.py](../native/src/go1_navigation/scripts/route_choices.py) | Pure CPU reachability selection. Called in one background worker, never ROS callbacks. | `validate_goal`, `choose` |
| [native/src/go1_navigation/scripts/search_map.py](../native/src/go1_navigation/scripts/search_map.py) | Map-aware SEARCH decisions; no ROS, identity models or velocity commands. | `center_box`, `in_box`, `box_distance`, `CenterReturn`, `CenterReturn.tick` |
| [native/src/go1_navigation/scripts/search_runtime.py](../native/src/go1_navigation/scripts/search_runtime.py) | SEARCH-only orchestration on the existing Nav2 actions and motion lease. | `SearchNavigator`, `SearchNavigator.suspend`, `SearchNavigator.force_center`, `SearchNavigator.invalidate`, `SearchNavigator.status` |
| [native/src/go1_navigation/scripts/set_goal.py](../native/src/go1_navigation/scripts/set_goal.py) | Update an existing laptop-leased session; never starts a motor session. | `main` |
| [native/src/go1_navigation/scripts/zed_adapter.py](../native/src/go1_navigation/scripts/zed_adapter.py) | Adapt native ZED camera odometry to the Go1 footprint and fixed start frame. | `tf_message`, `Adapter`, `Adapter.receive`, `Adapter.map_pose`, `Adapter.publish_map_correction` |
| [native/src/go1_navigation/scripts/zed_camera_supervisor.py](../native/src/go1_navigation/scripts/zed_camera_supervisor.py) | Own the native camera launch; bounded restarts only before origin commit. | `CameraSupervisor`, `CameraSupervisor.driver`, `CameraSupervisor.perception`, `CameraSupervisor.restart`, `CameraSupervisor.tick` |
| [native/src/go1_navigation/scripts/zed_startup.py](../native/src/go1_navigation/scripts/zed_startup.py) | Startup-only retry policy and ownership of a camera launch process group. | `stationary_driver`, `StartupRecovery`, `StartupRecovery.blocking`, `StartupRecovery.observe_camera`, `StartupRecovery.step` |
| [native/src/go1_navigation/src/live_world.cpp](../native/src/go1_navigation/src/live_world.cpp) | Configuration or support file; see the linked project module. | Entry point / declarations |

## Driver and motion guards

[Module documentation](modules/driver.md)

| File | Purpose | Start with |
| --- | --- | --- |
| [native/src/go1_navigation/include/go1_navigation/capture_sync.hpp](../native/src/go1_navigation/include/go1_navigation/capture_sync.hpp) | Exact nanosecond keys only: never interpolate through a rejected SDK pose. | Entry point / declarations |
| [native/src/go1_navigation/include/go1_navigation/command_deadline.hpp](../native/src/go1_navigation/include/go1_navigation/command_deadline.hpp) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [native/src/go1_navigation/include/go1_navigation/command_receiver.hpp](../native/src/go1_navigation/include/go1_navigation/command_receiver.hpp) | Transport timing failures mean STOP, not "the robot lost its posture". Every rejected message clears the active command. It never refreshes or preserves an older nonzero command. Invalid content remains a latched fault. | Entry point / declarations |
| [native/src/go1_navigation/include/go1_navigation/live_core.hpp](../native/src/go1_navigation/include/go1_navigation/live_core.hpp) | -1: passed without acceptance; 0: wait for matching accepted odometry; +1: exact approved capture. Never authorize interpolation across a rejection. | Entry point / declarations |
| [native/src/go1_navigation/include/go1_navigation/posture_gate.hpp](../native/src/go1_navigation/include/go1_navigation/posture_gate.hpp) | Pure state machine; no ROS, SDK, sockets, or automatically generated movement. Input command must already have passed command_at() and the navigation guard. | Entry point / declarations |
| [native/src/go1_navigation/include/go1_navigation/shutdown_sequence.hpp](../native/src/go1_navigation/include/go1_navigation/shutdown_sequence.hpp) | No velocity output exists in this controller: all shutdown packets are zero. It runs in the driver after its ROS command loop has stopped. | Entry point / declarations |
| [native/src/go1_navigation/include/go1_navigation/startup_sequence.hpp](../native/src/go1_navigation/include/go1_navigation/startup_sequence.hpp) | Match the audited visitor driver: position stand-up 6, then velocity mode 2 with a ZERO target. Feedback 0/1/2 at rest is not a walking acknowledgement. Idle 0 alone cannot establish posture: first observe a sustained stand-up acknowledgement (or an already-standing 1/2), then settle at zero velocity. | Entry point / declarations |
| [native/src/go1_navigation/include/go1_navigation/telemetry_recovery.hpp](../native/src/go1_navigation/include/go1_navigation/telemetry_recovery.hpp) | Runtime-only hold. The 250 ms zero-velocity deadline is unchanged. No speed is generated here and no fault can be cleared by this class. | Entry point / declarations |
| [native/src/go1_navigation/scripts/lease_bridge.py](../native/src/go1_navigation/scripts/lease_bridge.py) | Laptop lease and Unitree command boundary. No cloud processing or planning. | `Bridge`, `Bridge.callback`, `Bridge.rosout`, `Bridge.velocity_callback`, `Bridge.smoothed` |
| [native/src/go1_navigation/scripts/runtime_link.py](../native/src/go1_navigation/scripts/runtime_link.py) | Laptop round-trip freshness and recoverable motion lease; no ROS dependency. | `ChallengeReceiver`, `ChallengeReceiver.receive`, `ChallengeReceiver.diagnostics`, `OperatorLink`, `OperatorLink.observe` |
| [native/src/go1_navigation/src/go1_driver.cpp](../native/src/go1_navigation/src/go1_driver.cpp) | Go1 high-level commissioning transport. Uses the user's installed Unitree SDK. Its UDP thread overwrites movement fields and enforces monotonic deadlines on EVERY send; SDK metadata is initialized once, as in the visitor transport. | Entry point / declarations |

## Launch and worker processes

[Module documentation](modules/workers.md)

| File | Purpose | Start with |
| --- | --- | --- |
| [app/robot_agent/client.py](../app/robot_agent/client.py) | Host-side processes: isolated GPU vision and dialogue/audio RPC. | `MissionClient`, `MissionClient.start_vision`, `MissionClient.roster`, `MissionClient.call`, `MissionClient.close` |
| [app/robot_console.ps1](../app/robot_console.ps1) | Integrated visitor assistant, preserving the existing laptop heartbeat sender. Round-trip heartbeat. Brief gaps pause motion; the session stays open. | Entry point / declarations |
| [app/robot_remote.sh](../app/robot_remote.sh) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [app/robot_worker.py](../app/robot_worker.py) | One bounded language/audio bridge. Runs in the LangGraph environment. | `run` |
| [app/run.sh](../app/run.sh) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [native/go1_nav_service.py](../native/go1_nav_service.py) | Manage the navigation launch independently of SSH. | `unit_text`, `run`, `active`, `install`, `main` |
| [native/visitor_assistant_demo/resident_client.py](../native/visitor_assistant_demo/resident_client.py) | One outstanding request; a deadline kills the entire child process group. | `AudioOperationError`, `ResidentClient`, `ResidentClient.call`, `ResidentClient.close` |

## State and diagnostics

[Module documentation](modules/state.md)

| File | Purpose | Start with |
| --- | --- | --- |
| [app/collect_robot.py](../app/collect_robot.py) | Collect the application run and relevant native logs, without model/embedding/audio files. | `tail`, `collect` |
| [app/fast_agent/logging.py](../app/fast_agent/logging.py) | Append structured diagnostic events for a single dialogue run. | `RunLog`, `RunLog.say`, `RunLog.finish` |
| [app/robot_agent/solo.py](../app/robot_agent/solo.py) | Per-run identity storage for one-person role testing. | `_files`, `fingerprint`, `prepare`, `verify`, `gallery_scope` |
| [native/tools/collect_debug.py](../native/tools/collect_debug.py) | Read-only evidence: startup + recent missions. No ROS/SDK/motor connection. | `process_evidence`, `command`, `collect`, `main` |
| [native/tools/collect_run.py](../native/tools/collect_run.py) | Collect one run and summarize where latency or motion permission was lost. | `main` |
| [native/tools/run_summary.py](../native/tools/run_summary.py) | Read-only run counts and heartbeat exits, independent of saved gallery files. | `summarize`, `main` |
| [native/visitor_assistant_demo/storage.py](../native/visitor_assistant_demo/storage.py) | Atomic data writes; the enrollment lock is shared with the existing addon. | `read_json`, `atomic_json`, `enrollment_lock` |
| [native/visitor_assistant_demo/visitor_names.py](../native/visitor_assistant_demo/visitor_names.py) | Confirmed visitor names, separate from expertise and supervisor enrollment. | `normalized`, `clean_name`, `introduced_name`, `valid_key`, `recognition_key` |

## Installation tooling

[Module documentation](modules/setup.md)

| File | Purpose | Start with |
| --- | --- | --- |
| [app/audio_cli.py](../app/audio_cli.py) | Stationary audio interaction, with real operator-identified supervisor speech. | `archive`, `main_async`, `main` |
| [app/cli.py](../app/cli.py) | Text-only visitor trial. All inputs stay local; all writes stay in this folder. | `roster`, `progress`, `Console`, `Console.read`, `Console.get` |
| [app/fast_agent/live_checks.py](../app/fast_agent/live_checks.py) | Live model and live RAG acceptance cases, never imported by runtime routing. | `evaluate`, `canary`, `isolated_cases`, `probe`, `recent_isolated_cases` |
| [app/integration_check.py](../app/integration_check.py) | Read-only check of the integrated application and installed native interfaces. | `check` |
| [app/robot_agent/__init__.py](../app/robot_agent/__init__.py) | Connect dialogue to physical encounters without issuing motor commands. | Entry point / declarations |
| [app/robot_check.py](../app/robot_check.py) | Read-only source/API and model-manifest inspection; no robot connections. | `check` |
| [native/BUILD_ID.txt](../native/BUILD_ID.txt) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [native/assets/osnet_provenance.json](../native/assets/osnet_provenance.json) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [native/config/people_behavior.json](../native/config/people_behavior.json) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [native/licenses/INSIGHTFACE_MODEL_NOTICE.txt](../native/licenses/INSIGHTFACE_MODEL_NOTICE.txt) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [native/licenses/OSNET_CODE_LICENSE.txt](../native/licenses/OSNET_CODE_LICENSE.txt) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [native/licenses/face_detection_yunet_LICENSE.txt](../native/licenses/face_detection_yunet_LICENSE.txt) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [native/licenses/face_recognition_sface_LICENSE.txt](../native/licenses/face_recognition_sface_LICENSE.txt) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [native/licenses/person_reid_youtureid_LICENSE.txt](../native/licenses/person_reid_youtureid_LICENSE.txt) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [native/src/go1_navigation/CMakeLists.txt](../native/src/go1_navigation/CMakeLists.txt) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [native/src/go1_navigation/config/nav2.yaml](../native/src/go1_navigation/config/nav2.yaml) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [native/src/go1_navigation/config/navigation.yaml](../native/src/go1_navigation/config/navigation.yaml) | +X initial forward; +Y left. Hard bounds include a 1 m buffer around soft bounds. | Entry point / declarations |
| [native/src/go1_navigation/config/nominal_mount.yaml](../native/src/go1_navigation/config/nominal_mount.yaml) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [native/src/go1_navigation/config/zed_navigation.yaml](../native/src/go1_navigation/config/zed_navigation.yaml) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [native/tools/build.sh](../native/tools/build.sh) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [native/tools/calibrate_realsense.py](../native/tools/calibrate_realsense.py) | Stationary camera-to-camera calibration; no motor or goal interfaces. | `tag_svg`, `board_pose`, `delta`, `main` |
| [native/tools/configure.py](../native/tools/configure.py) | Generate configuration for installed ROS2 Humble APIs. | `generate` |
| [native/tools/dds_transport.py](../native/tools/dds_transport.py) | Project transport configuration and reproducible diagnostics; no ROS calls. | `snapshot`, `validate` |
| [native/tools/env.sh](../native/tools/env.sh) | Source this file from system bash, outside the perception virtual environment. | Entry point / declarations |
| [native/tools/install_dependencies.sh](../native/tools/install_dependencies.sh) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [native/tools/native_log_check.py](../native/tools/native_log_check.py) | Reject TF threading regressions even when native map output looks healthy. | `assert_no_tf_thread_errors` |
| [native/tools/preflight.py](../native/tools/preflight.py) | Read-only package, plugin, configuration, process and transport preflight. | `main` |
| [native/tools/run_nav.sh](../native/tools/run_nav.sh) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [native/tools/runtime_check.py](../native/tools/runtime_check.py) | Validate installed interfaces without initializing ROS or sending commands. | `run` |
| [native/tools/status.sh](../native/tools/status.sh) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [native/tools/test_adapter_native.py](../native/tools/test_adapter_native.py) | Installed adapter + actual DDS/TF, isolated topics; no SDK or motor nodes. | `key`, `spin`, `settle`, `main` |
| [native/tools/test_arm_native.py](../native/tools/test_arm_native.py) | Arm reply/status ordering over isolated ROS DDS. No robot command publishers. | `Server`, `Server.snapshot`, `Server.arm`, `Server.stop`, `Server.publish` |
| [native/tools/test_dds_transport_native.py](../native/tools/test_dds_transport_native.py) | Separate DDS participants under image traffic, with a late/restarted writer. | `make_image_sample`, `verify_image_binding`, `worker`, `main` |
| [native/tools/test_follower_native.py](../native/tools/test_follower_native.py) | Real ROS messages + DDS + capture-time TF, isolated topics. No motors/camera. | `CaptureFixture`, `CaptureFixture.receive_objects`, `CaptureFixture.receive_approved`, `CaptureFixture.process`, `CaptureFixture.ingest_people` |
| [native/tools/test_native.py](../native/tools/test_native.py) | Jetson gate: real mapper, Nav2 Smac/MPPI and smoother, synthetic inputs only. | `Fixture`, `Fixture.latch`, `Fixture.publish_rigid_transform`, `Fixture.guard`, `Fixture.receive_map` |
| [native/tools/test_offline.py](../native/tools/test_offline.py) | Host regression suite. No ROS middleware, camera, robot or motor commands. | `main` |
| [native/tools/test_people_native.py](../native/tools/test_people_native.py) | Actual installed ROS image/object types and capture helpers; no publishers. | `main` |
| [native/tools/test_recovery_native.py](../native/tools/test_recovery_native.py) | Installed recovery service over isolated DDS. No command publishers or SDK. | `Fixture`, `Fixture.check`, `Fixture.observe`, `spin`, `main` |
| [native/tools/test_startup_native.py](../native/tools/test_startup_native.py) | Actual adapter startup over DDS with simulated camera services/data only. | `make_test_roi`, `run_case` |
| [native/tools/verify_build.py](../native/tools/verify_build.py) | Bind native-gate success to exactly the source/configuration that was tested. | `digest`, `main` |
| [scripts/build_guide.py](../scripts/build_guide.py) | Build offline project documentation from Markdown, architecture data and source. | `slug`, `pages`, `Renderer`, `Renderer.inline`, `Renderer.diagram` |
| [scripts/build_reference.py](../scripts/build_reference.py) | Build a navigable file reference from project modules and actual source definitions. | `module_for`, `catalog`, `main` |
| [scripts/common.py](../scripts/common.py) | Jetson deployment paths and shared filesystem helpers. | `sha`, `read`, `run`, `native_digest` |
| [scripts/doctor.py](../scripts/doctor.py) | Read-only checks of installed source, native gate, packages and model assets. | `main` |
| [scripts/install_service.py](../scripts/install_service.py) | Install an inactive managed service for the chosen local robot account. | `main` |
| [scripts/models.py](../scripts/models.py) | Prepare model assets separately from robot launch. | `install_bytes`, `download`, `text_models`, `gestures`, `speech` |
| [scripts/setup.py](../scripts/setup.py) | Stage the application on a fresh, prepared Jetson; default is a printed plan. | `check_destinations`, `copy_source`, `validate_wheel`, `main` |
| [scripts/test.py](../scripts/test.py) | Run offline regression suites. No SSH, ROS launch or robot connection. | `main` |
| [scripts/update_checksums.py](../scripts/update_checksums.py) | Record source checksums after reviewed edits; run tests before distributing. | `refresh` |
| [scripts/verify_source.py](../scripts/verify_source.py) | Compare packaged or installed files with source checksums without running them. | `verify` |
| [requirements/audio.txt](../requirements/audio.txt) | Explicit non-GPU support packages. setup.py installs the two supplied GPU wheels, faster-whisper and Piper separately without resolving CPU ORT. | Entry point / declarations |
| [requirements/dialogue.txt](../requirements/dialogue.txt) | Direct dependencies observed on the source Jetson, 2026-12-01. | Entry point / declarations |
| [requirements/people.txt](../requirements/people.txt) | ROS and TensorRT come from JetPack/ROS system packages. | Entry point / declarations |
| [requirements/review.txt](../requirements/review.txt) | Dependencies for local development and automated Linux host tests. Jetson runtime environments use their separate requirement files. | Entry point / declarations |
| [config/model-assets/gestures/manifest.json](../config/model-assets/gestures/manifest.json) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [config/model-assets/piper_voice/en_US-amy-low.onnx.json](../config/model-assets/piper_voice/en_US-amy-low.onnx.json) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [config/model-assets/text_models/encoder/config.json](../config/model-assets/text_models/encoder/config.json) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [config/model-assets/text_models/model_revisions.json](../config/model-assets/text_models/model_revisions.json) | Configuration or support file; see the linked project module. | Entry point / declarations |
| [config/model-assets/text_models/reranker/config.json](../config/model-assets/text_models/reranker/config.json) | Configuration or support file; see the linked project module. | Entry point / declarations |
