# Using the visitor assistant

Commands below assume [installation](installation.md) is complete. Stationary speech needs its speech/text/LLM assets; enrollment and moving operation also need the target native build and camera/identity assets. Replace `192.168.1.220` and `arash` with the Jetson address and Linux account in your installation.

## Choose a mode

| Mode | Components used | What it establishes |
| --- | --- | --- |
| Text `chat` | Dialogue, KB, local model | Text routing and evidence behavior |
| Stationary `audio` | Text stack plus microphone/speaker | Speech and manual role handoff |
| `-Observe` | Camera and gesture path | Visible request detection |
| Enrollment | Camera, recognition, spoken registration | Confirmed supervisor appearance binding |
| Moving console | All integrated components | Physical interaction, assessed on the robot |

## Text conversation

```bash
cd /mnt/nvme/projects/go1_langgraph/go1_fast_robot_r1
bash run.sh index
bash run.sh chat --available arash --switch-model
```

`index` checks CUDA retrieval and builds the derived text index. The text session does not move the robot or establish a visual identity.

## Stationary speech test

On Windows, from the extracted repository:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\app\robot_console.ps1 -Stationary -SoloTest -VisitorName Maya -AvailableSupervisors arash -JetsonIP 192.168.1.220 -RobotUser arash
```

This branch starts the speech/dialogue adapter without navigation or a camera. Use the console's `/status`, `/staff arash`, `/visitor`, `/pause` and `/retry` controls as appropriate; `/quit` ends the session. Staff handoff is manually role-played in this mode. It is not an identity or navigation test. `-PushToTalk` is intentionally rejected by the launcher.

Equivalent Jetson command:

```bash
cd /mnt/nvme/projects/go1_langgraph/go1_fast_robot_r1
bash run.sh audio --available arash --name Maya --switch-model
```

`--switch-model` may unload the other recognized visitor model from Ollama. An unrelated resident model causes a clear error; inspect `ollama ps` before deciding what to unload.

## Enroll the supervisor first

Close the Windows motion/people console before enrollment. The robot must already be in its supported standing condition, with its tested flat-room setup and hardware stop control available. Enrollment uses the camera/navigation service and driver telemetry, while its port lock blocks concurrent motion-console arming.

On the Jetson:

```bash
cd /mnt/nvme/projects/go1_ros_people_v1
sudo /usr/bin/python3 go1_nav_service.py start
sudo /usr/bin/python3 go1_nav_service.py logs
```

Wait for actual `NAV_READY` and inspect any hold/error. A systemd `active` state alone is insufficient. Exit the log viewer to return to the shell; that does not stop the service.

Initialize the configured names and start guided registration:

```bash
cd /mnt/nvme/projects/go1_ros_people_v1
/mnt/nvme/venvs/go1_people/bin/python -m visitor_assistant_demo.cli init-roster
bash supervisor_enrollment/run_enrollment.sh --face-source zed
```

Say the configured supervisor's name, follow the requested views, stand roughly 1.8–2 m ahead with your body visible, and confirm the enrollment readback. Look for `SUPERVISOR_REGISTERED`. Say “finish” when done. Interrupted captures are discarded; the program waits for readiness before a new transaction. Replacing an existing identity requires the program's explicit capture confirmation.

```bash
/mnt/nvme/venvs/go1_people/bin/python -m visitor_assistant_demo.cli roster
```

Check `binding_status` for the supervisor. Enrollment and session availability are separate: the main launch still needs `-AvailableSupervisors arash` (or `fallah`/`both`). Visibility does not automatically grant availability. The ZED path is the default; do not select RealSense until its missing extrinsic calibration has been supplied and checked.

The native CLI manages the roster; name initialization does not load the KB or inference models. Dialogue documents live under `app/knowledge`.

## Camera-only observation

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\app\robot_console.ps1 -Observe -JetsonIP 192.168.1.220 -RobotUser arash
```

This runs the existing camera gesture-observation branch. Close competing camera users first. It does not validate physical supervisor delivery.

## Moving visitor-assistant run

Once stationary speech, camera readiness and enrollment are working, use the robot launcher. This command permits movement:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\app\robot_console.ps1 -AvailableSupervisors arash -FaceSource zed -Distance 2.0 -JetsonIP 192.168.1.220 -RobotUser arash
```

Keep the Windows window open; it owns the session heartbeat. An open palm/wave requests interaction. The application can answer, seek an enrolled supervisor and return to the visitor. For one-person role testing, add `-SoloTest -VisitorName Maya`; the integrated code uses a private copy of identity data for that run. This does not replace normal multi-person testing.

The configured room profile is **flat, confirmed clear**, with a soft rectangle `x=[-1,4], y=[-2,2]` metres and hard bounds `x=[-2,5], y=[-3,3]`, relative to the initial frame. These are not a saved map of your current room. The source also contains speed/footprint/age limits and stop gates; review `native/src/go1_navigation/config/navigation.yaml` before another venue. Changing native configuration requires rebuilding and retesting.

## Stop and inspect

Ctrl+C closes the motion-console heartbeat; existing lease/watchdog behavior handles loss of that lease. To stop the service explicitly on the Jetson:

```bash
sudo /usr/bin/python3 /mnt/nvme/projects/go1_ros_people_v1/go1_nav_service.py stop
```

Do not use the log viewer's closure as a stop command. Use the physical controller/stop procedure for immediate intervention on hardware.

For a current-run diagnostic archive:

```bash
cd /mnt/nvme/projects/go1_langgraph/go1_fast_robot_r1
bash run.sh collect
```

That archive may include conversation text and identifiers, even though the collector excludes raw audio/embedding files. Review it before sharing; it is not part of this public source repository.

## Check an end-to-end interaction

1. Ask a documented lab question and inspect the supplied evidence and spoken answer.
2. Ask for an enrolled supervisor's help with a specific question; check that the forwarded request preserves that question.
3. Change to a different subject; check that the previous subject is not inserted into the new request.
4. Give a supervisor response; verify it returns to the correct visitor/session once.
5. Test unavailable supervisor, interrupted speech and visitor departure using the existing recovery controls.
6. In the controlled robot area, verify gesture binding, stopping, supervisor recognition and return-to-visitor behavior. Record observed failures rather than treating offline tests as physical success.
