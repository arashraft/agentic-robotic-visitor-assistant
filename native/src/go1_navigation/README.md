# Navigation and perception

Start at `launch/navigation.launch.py` for the component graph. In `scripts/`, read `people_mission.py` for the mission, `human_follow.py` for following, `continuous_goal.py` for goals, `embedding_worker.py` for recognition, and `zed_adapter.py` for camera coordinates. `src/live_world.cpp` builds the live world; `src/go1_driver.cpp` owns the guarded Unitree SDK interface. Control-policy headers are in `include/go1_navigation/`.
