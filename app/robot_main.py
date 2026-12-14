#!/usr/bin/env python3
"""Launch dialogue over the Go1 navigator."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import time

PACKAGE = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get('GO1_NAV_ROOT', '/mnt/nvme/projects/go1_ros_people_v1')).resolve()
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(SOURCE / 'src/go1_navigation/scripts'))


def make_node():
    from visitor_assistant_demo.robot_mission import RobotMission, FlowPort
    from follower_core import track_id
    from robot_agent.flow import FastFlow
    from robot_agent.presence import frame_sample, observation, FRESH_S

    class FastRobotMission(RobotMission):
        def __init__(self, args, client):
            from robot_agent.solo import gallery_scope

            with gallery_scope(client.solo_root):
                super().__init__(args, client)
            self.flow = FastFlow(FlowPort(self))
            self.vision_report_at = 0.0

        def embedding_status(self, msg):
            super().embedding_status(msg)
            now = time.monotonic()
            if now >= getattr(self, 'embedding_report_at', 0.0):
                self.embedding_report_at = now + 5.0
                state = self.embedding_state
                self.emit_flow(
                    'GPU_EMBEDDINGS',
                    backend=state.get('backend'),
                    state=state.get('state'),
                    model_key=state.get('model_key'),
                    network_seconds=state.get('network_seconds'),
                    error=state.get('error'),
                    desired_warm=state.get('desired_warm'),
                )

        def ingest_people(self, ns, people, msg):
            self.classic_frame = frame_sample(
                ns, people, msg.objects, track_id, self.guard_state[1].get('pose')
            )
            super().ingest_people(ns, people, msg)

        def classic_observation(self, status):
            return observation(
                getattr(self, 'classic_frame', None),
                self.get_clock().now().nanoseconds * 1e-9,
                (self.encounter or {}).get('track'),
                status.get('same_encounter'),
                self.a.distance,
            )

        def classic_search_ready(self):
            sample = getattr(self, 'classic_frame', None)
            return bool(
                sample
                and -0.02 <= (self.get_clock().now().nanoseconds - sample['ns']) * 1e-9 <= FRESH_S
                and self.started
                and self.alive
                and not self.paused
                and self.stopped()
            )

        def submit(self, op, **kwargs):
            if op == 'gesture':
                return super().submit(op, **kwargs)
            if op in ('route', 'listen', 'robot_say', 'playback_ack'):
                kwargs.setdefault('proof', self.proof())
            # Audio health may need one worker warm after an audio-process exit.
            # All calls are in the background pool, never in the ROS control tick.
            timeout = (
                230
                if op == 'audio_health'
                else 110 if op == 'listen' else 620 if op == 'robot_say' else 30
            )
            return self.audio_pool.submit(self.client.call, op, timeout=timeout, **kwargs)

        def choose_gesture(self, result, epoch):
            now = time.monotonic()
            if now >= self.vision_report_at:
                self.vision_report_at = now + 5.0
                self.emit_flow(
                    'GPU_VISION',
                    providers=result.get('providers'),
                    inference_s=result.get('inference_s'),
                    worker_s=result.get('worker_s'),
                    rpc_s=result.get('rpc_s'),
                    error=result.get('error'),
                    frame_age_s=(self.get_clock().now().nanoseconds - result['stamp_ns']) * 1e-9,
                    identity_in_idle=False,
                )
            return super().choose_gesture(result, epoch)

    return FastRobotMission


def main():
    from robot_check import check

    report = check(SOURCE)
    print('FAST_ROBOT_COMPATIBILITY', json.dumps(report), flush=True)
    from robot_agent.client import MissionClient
    import rclpy

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--token', required=True)
    p.add_argument('--distance', type=float, default=2.0)
    p.add_argument('--clear-start', action='store_true')
    p.add_argument('--observe', action='store_true')
    p.add_argument('--audio-root', default='/mnt/nvme/projects/go1_simple_demo')
    p.add_argument('--image-topic', default='/zed/zed_node/rgb/color/rect/image')
    p.add_argument('--info-topic', default='/zed/zed_node/rgb/color/rect/camera_info')
    p.add_argument('--mic-threshold', type=float)
    p.add_argument('--warm-check', action='store_true')
    p.add_argument(
        '--solo-test',
        action='store_true',
        help='Use a private gallery/name store for one person playing both roles',
    )
    p.add_argument('--visitor-name', default='Maya')
    a = p.parse_args()
    if not a.visitor_name.strip() or len(a.visitor_name) > 40:
        p.error('Use a visitor name of 1–40 characters')
    if len(a.token) != 32 or any(c not in '0123456789abcdef' for c in a.token):
        p.error('Use the laptop launcher')
    if not a.clear_start and not a.warm_check:
        p.error('Use the existing standing/clear-room setup')
    python = Path(
        os.environ.get(
            'GO1_FAST_PYTHON',
            '/mnt/nvme/projects/go1_langgraph/go1_dialogue_reference_r2/.venv/bin/python',
        )
    )
    if not python.is_file():
        p.error('LangGraph Python is missing; set GO1_FAST_PYTHON')
    stamp = time.strftime('%Y%m%d_%H%M%S') + '_' + a.token[:8]
    output = PACKAGE / 'var/robot_runs' / stamp
    output.mkdir(parents=True, exist_ok=False)
    (PACKAGE / 'var/LAST_ROBOT_RUN.txt').write_text(str(output))
    native_run = Path((SOURCE / 'runs/LATEST.txt').read_text().strip())
    (output / 'configuration.json').write_text(
        json.dumps(
            dict(
                source=str(SOURCE),
                native_run=str(native_run),
                compatibility=report,
                revision='GO1_SOLO_INTERACTION',
                enrollment_replaced=False,
                solo_test=a.solo_test,
                visitor_name=a.visitor_name if a.solo_test else None,
            ),
            indent=2,
        )
    )
    lockpath = SOURCE / 'runtime/visitor_foundation_llm.lock'
    lockpath.parent.mkdir(parents=True, exist_ok=True)
    with lockpath.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Acquired the same mission lease used by the original conversation runner.
        (SOURCE / 'runtime/visitor_assistant_demo/cancel_audio').unlink(missing_ok=True)
        solo_root = None
        if a.solo_test:
            from robot_agent.solo import prepare

            solo_root = prepare(SOURCE, output)
            print(
                'SOLO_TEST',
                json.dumps(
                    dict(
                        visitor=a.visitor_name,
                        identity_storage=str(solo_root),
                        original_enrollment_writes=False,
                        roles='visitor, then selected supervisor, then visitor',
                        distinct_people_verified=False,
                    )
                ),
                flush=True,
            )
        with MissionClient(
            PACKAGE, SOURCE, output, python, solo_root=solo_root, visitor_name=a.visitor_name
        ) as client:
            for op, kw in [
                ('warm_text', {}),
                ('warm_llm', {}),
                ('warm_speech', dict(mic_threshold=a.mic_threshold)),
                ('warm_gesture', {}),
                ('gpu_status', {}),
            ]:
                print(
                    'FAST_ROBOT_STARTING',
                    json.dumps(dict(stage=op, log_folder=str(output))),
                    flush=True,
                )
                print(op.upper(), json.dumps(client.call(op, timeout=240, **kw)), flush=True)
            print('FAST_ROBOT_LOG_FOLDER:', output, flush=True)
            if a.warm_check:
                return
            rclpy.init()
            node = None
            try:
                node = make_node()(a, client)

                def stop(*_):
                    node.alive = False
                    node.stop_reason = 'Visitor operator exit'

                for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                    signal.signal(sig, stop)
                print(
                    'FAST_ROBOT_READY: palm/wave; conversation; real supervisor trip; goodbye/departure resumes search. Commands: end, retry, q.',
                    flush=True,
                )
                node.run()
            finally:
                if node is not None:
                    node.close()
                    node.destroy_node()
                rclpy.try_shutdown()


if __name__ == '__main__':
    main()
