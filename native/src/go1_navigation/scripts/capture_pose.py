"""Exact accepted camera poses; no ROS imports, interpolation or time rewriting."""

from collections import OrderedDict
import numpy as np
from nav_geometry import matrix


def stamp_ns(stamp):
    return int(stamp.sec) * 1000000000 + int(stamp.nanosec)


class AcceptedCameraPoses:
    def __init__(self):
        self.poses = OrderedDict()

    def add(self, msg):
        if msg.header.frame_id != 'go1_odom' or msg.child_frame_id != 'zed_camera_link':
            raise ValueError('ACCEPTED_CAMERA_POSE_FRAME_MISMATCH')
        ns = stamp_ns(msg.header.stamp)
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        values = np.array([p.x, p.y, p.z, q.x, q.y, q.z, q.w], dtype=float)
        if (
            ns <= 0
            or not np.isfinite(values).all()
            or abs(np.dot(values[3:], values[3:]) - 1.0) > 0.001
        ):
            raise ValueError('INVALID_ACCEPTED_CAMERA_POSE')
        if ns not in self.poses:
            self.poses[ns] = matrix(p, q)
            self.poses = OrderedDict(sorted(self.poses.items()))
            while len(self.poses) > 120:
                self.poses.popitem(last=False)

    def get(self, ns):
        return self.poses.get(ns)
