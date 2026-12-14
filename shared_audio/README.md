# Shared audio and model primitives

`audio/live_audio.py` owns PulseAudio device selection and recording. `config/system.yaml` configures microphone/playback. `visitor_assistant/settings.py` reads ASR and text-model settings. `visitor_assistant/models.py` loads the ONNX encoder/reranker. The resident Whisper/Piper worker is `native/supervisor_enrollment/audio_worker.py`.
