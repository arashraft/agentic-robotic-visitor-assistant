# Audio interaction

Start at `controller.py` for conversation phases and the speech outbox. `client.py` owns the cancellable speech process. `app.py` handles terminal controls. Waveform capture, Whisper and Piper are implemented by the worker reached through `app/tools/audio_worker.py`.
