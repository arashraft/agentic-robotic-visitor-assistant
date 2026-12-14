#!/usr/bin/python3
"""Separate DDS participants under image traffic, with a late/restarted writer.

Isolated topic prefix. No camera, Unitree SDK, service calls or motor commands.
Production env.sh applies to every subprocess. Run this before hardware launch.
"""
import argparse
from array import array
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import uuid


def make_image_sample(image_type):
    """Use Image's uint8[] payload, not ByteMultiArray's octet[] binding."""
    sample = image_type()
    sample.height = 1200
    sample.width = 1920
    sample.encoding = 'mono8'
    sample.is_bigendian = 0
    sample.step = sample.width
    sample.data = array('B', b'\x71' * (sample.step * sample.height))
    return sample


def verify_image_binding():
    # Exercise the installed ROS Python setter AND native serialization before
    # creating participants, so a type-binding error has a direct explanation.
    from sensor_msgs.msg import Image
    from rclpy.serialization import serialize_message, deserialize_message

    sample = make_image_sample(Image)
    restored = deserialize_message(serialize_message(sample), Image)
    if (
        restored.width != 1920
        or restored.height != 1200
        or restored.step != 1920
        or restored.encoding != 'mono8'
        or restored.data != sample.data
    ):
        raise RuntimeError('Synthetic Image serialization did not preserve layout/payload')
    print(
        'NATIVE DDS IMAGE BINDING PASS: sensor_msgs/Image mono8, 2304000 bytes, serialization round trip',
        flush=True,
    )


def worker(role, namespace, duration):
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String
    from sensor_msgs.msg import Image

    rclpy.init()
    node = rclpy.create_node('fixture_' + role, namespace=namespace)
    pub = (
        node.create_publisher(String, 'pulse', 1)
        if role == 'pulse'
        else node.create_publisher(
            Image, 'image', QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        )
    )
    sample = make_image_sample(Image) if role == 'image' else None
    seq = 0

    def emit():
        nonlocal seq
        seq += 1
        if role == 'pulse':
            pub.publish(String(data=json.dumps(dict(seq=seq, ns=time.monotonic_ns()))))
        else:
            sample.header.stamp = node.get_clock().now().to_msg()
            pub.publish(sample)

    node.create_timer(0.05 if role == 'pulse' else 1.0 / 15.0, emit)
    end = time.monotonic() + duration
    try:
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker', choices=('pulse', 'image'))
    p.add_argument('--namespace')
    p.add_argument('--duration', type=float, default=40.0)
    args = p.parse_args()
    if args.worker:
        return worker(args.worker, args.namespace, args.duration)
    from dds_transport import validate

    root = Path(__file__).resolve().parents[1]
    transport = validate(root)
    verify_image_binding()
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rclpy.utilities import get_rmw_implementation_identifier
    from std_msgs.msg import String
    from sensor_msgs.msg import Image

    rclpy.init()
    node = rclpy.create_node(
        'transport_observer', namespace='/go1_dds_test_' + uuid.uuid4().hex[:10]
    )
    pulses = []
    images = []
    children = []
    logs = []
    ns = node.get_namespace()
    script = str(Path(__file__).resolve())

    def pulse(msg):
        d = json.loads(msg.data)
        now = time.monotonic()
        pulses.append((now, now - d['ns'] * 1e-9, d['seq']))

    node.create_subscription(String, 'pulse', pulse, 1)
    node.create_subscription(
        Image,
        'image',
        lambda msg: images.append((time.monotonic(), len(msg.data))),
        QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
    )

    def spin(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.02)
            for process in children:
                if process.poll() is not None:
                    raise RuntimeError('Transport fixture exited unexpectedly')

    def start(role, directory):
        file = (Path(directory) / (role + '_' + str(len(logs)) + '.log')).open('w+')
        logs.append(file)
        process = subprocess.Popen(
            [sys.executable, script, '--worker', role, '--namespace', ns],
            stdout=file,
            stderr=subprocess.STDOUT,
        )
        children.append(process)
        return process

    def stop(process):
        children.remove(process)
        process.send_signal(signal.SIGINT)
        end = time.monotonic() + 3.0
        while process.poll() is None and time.monotonic() < end:
            # Keep receiving status while the other participant shuts down;
            # waiting synchronously here would create an artificial test gap.
            rclpy.spin_once(node, timeout_sec=0.02)
        if process.poll() is None:
            process.kill()
            process.wait(timeout=3.0)

    try:
        assert get_rmw_implementation_identifier() == 'rmw_fastrtps_cpp'
        with tempfile.TemporaryDirectory(prefix='go1_dds_gate_') as directory:
            try:
                start('pulse', directory)
                end = time.monotonic() + 8.0
                while len(pulses) < 10 and time.monotonic() < end:
                    spin(0.1)
                if len(pulses) < 10:
                    raise RuntimeError('No status stream before image writer start')
                begin = time.monotonic()
                image_phases = []
                for cycle in range(2):
                    count = len(images)
                    process = start('image', directory)
                    end = time.monotonic() + 8.0
                    while len(images) - count < 5 and time.monotonic() < end:
                        spin(0.1)
                    if len(images) - count < 5:
                        raise RuntimeError('Camera-sized samples not arriving')
                    a = time.monotonic()
                    spin(3.0)
                    b = time.monotonic()
                    phase = [t for t, size in images if a <= t <= b and size == 1920 * 1200]
                    gaps = [y - x for x, y in zip([a] + phase, phase + [b])]
                    image_phases.append(
                        dict(cycle=cycle, count=len(phase), max_gap_s=round(max(gaps), 4))
                    )
                    if len(phase) < 20 or max(gaps) > 0.6:
                        raise RuntimeError('UDP image transport too slow: ' + str(image_phases[-1]))
                    stop(process)
                    spin(0.5)
                end = time.monotonic()
                recent = [r for r in pulses if begin <= r[0] <= end]
                if not recent:
                    raise RuntimeError('Status stream stopped after image writer appeared')
                ts = [begin] + [r[0] for r in recent] + [end]
                max_gap = max(b - a for a, b in zip(ts, ts[1:]))
                ages = sorted(r[1] for r in recent)
                stats = dict(
                    status_samples=len(recent),
                    max_status_gap_s=round(max_gap, 4),
                    status_age_p95_s=round(ages[int(0.95 * (len(ages) - 1))], 4),
                    images=image_phases,
                    middleware=get_rmw_implementation_identifier(),
                    transport=transport,
                )
                if max_gap > 0.5 or stats['status_age_p95_s'] > 0.2:
                    raise RuntimeError('Status stream stalled under camera traffic: ' + str(stats))
                print('NATIVE DDS TRANSPORT PASS ' + json.dumps(stats), flush=True)
            except Exception:
                for file in logs:
                    file.flush()
                    file.seek(0)
                    print(file.read()[-2500:], file=sys.stderr)
                raise
            finally:
                for process in list(children):
                    stop(process)
                for file in logs:
                    file.close()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
