# Troubleshooting

| Symptom | What to check next |
| --- | --- |
| Source hash differs | Compare the actual file against `config/source-checksums.json`. Keep the newer/edited installed file for review; do not replace it automatically. |
| `Build/native gate missing or source changed` | On the Jetson, run the complete `native/tools/build.sh` and resolve its first failing stage. Do not manually create a passed marker. |
| `CUDAExecutionProvider` absent | Check the speech/retrieval environment's compatible GPU ORT wheel. A CPU wheel may have shadowed it. Do not reinstall JetPack or blindly upgrade all packages. |
| Whisper model not cached | Run the speech preparation group as the same robot user. Runtime is deliberately offline; root's cache is not the robot user's cache. |
| `Other resident models` | Inspect `ollama ps`. The runtime only switches its two known visitor model aliases automatically; it will not unload arbitrary models. |
| Audio source/sink missing over SSH | Inspect `pactl list short sources` and `pactl list short sinks` in the active robot user's session. The shared environment script connects to that user's PulseAudio socket. |
| RealSense calibration missing | Use the documented default ZED source. Supply measured extrinsics and verify the transform before intentionally choosing RealSense. |
| Supervisor `NOT_ENROLLED`/`GALLERY_MISSING` | Initialize names, complete guided enrollment and check the roster. Do not fabricate gallery records. |
| Supervisor `MODEL_CHANGED` | Recognition profile changed. Review the model change and reenroll with the matching profile. |
| Supervisor visible but not available | Enrollment/visibility and session availability are separate. Set the correct `-AvailableSupervisors` value. |
| Enrollment pauses repeatedly | Read the first hold reason/telemetry; stabilize driver/camera readiness. The capture is deliberately discarded across interruption. |
| UDP 41001 in use | Close the old motion console or enrollment session. Only one may own that port. Do not kill unrelated processes indiscriminately. |
| Stationary staff response goes to wrong role | Use `/status`, `/staff arash` and `/visitor` deliberately; stationary mode uses manual role handoff. Check the pending request before responding. |
| KB index stale / identity mismatch | Validate source, then run the deployed `bash run.sh index`. Keep the new corpus and encoder identities together. |
| Old question contaminates a new one | Capture the exact current utterance, selected source IDs, request packet and delivery state. Reproduce the utterance in a regression test and inspect the question and evidence bindings. |
| Native service is active but no `NAV_READY` | Inspect the service logs. Process existence is not successful camera/driver readiness. |

For service diagnostics on the Jetson:

```bash
sudo /usr/bin/python3 /mnt/nvme/projects/go1_ros_people_v1/go1_nav_service.py diagnose
```

For a source-only check use `scripts/verify_source.py`. For installed dependencies/assets use `scripts/doctor.py`. For dialogue run artifacts use the deployed `bash run.sh collect` and review the text before sharing it.
