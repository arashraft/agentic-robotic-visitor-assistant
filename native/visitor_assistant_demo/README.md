# Interaction, gestures and roster

Start at `robot_flow.py` for the physical interaction sequence and `robot_mission.py` for its navigation adapter. `gesture_range.py` detects palm/wave requests; `gesture_binding.py` binds them to a person. `roster.py` manages supervisor eligibility; `cli.py` exposes roster commands. `resident_client.py` is the subprocess transport. Audio recovery and identity helpers are shared with the speech worker.
