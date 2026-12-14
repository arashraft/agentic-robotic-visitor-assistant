"""One RealSense owner. Color/depth run independently of navigation callbacks."""

from collections import deque
import threading
import time
import numpy as np


class RealSenseSource:
    def __init__(self, serial=''):
        import pyrealsense2 as rs

        self.rs = rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        if serial:
            cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
        cfg.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
        self.profile = self.pipe.start(cfg)
        device = self.profile.get_device()
        self.serial = device.get_info(rs.camera_info.serial_number)
        for sensor in device.query_sensors():
            if sensor.supports(rs.option.global_time_enabled):
                sensor.set_option(rs.option.global_time_enabled, 1)
        self.scale = device.first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)
        self.frames = deque(maxlen=12)
        self.lock = threading.Lock()
        self.alive = True
        self.error = None
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        try:
            while self.alive:
                raw = self.pipe.wait_for_frames(1000)
                fs = self.align.process(raw)
                color = fs.get_color_frame()
                depth = fs.get_depth_frame()
                if not color or not depth:
                    continue
                # Global time is mandatory for cross-camera association.
                if color.get_frame_timestamp_domain() != self.rs.timestamp_domain.global_time:
                    self.error = 'WAITING_REALSENSE_GLOBAL_TIME'
                    continue
                intr = color.profile.as_video_stream_profile().intrinsics
                # Captured D435I color intrinsics report inverse Brown with
                # exactly zero coefficients: then the mapping is pinhole.
                # Nonzero inverse Brown still needs its proper SDK mapping.
                zero_distortion = (
                    np.isfinite(intr.coeffs).all() and np.count_nonzero(intr.coeffs) == 0
                )
                if not zero_distortion and intr.model not in (
                    self.rs.distortion.none,
                    self.rs.distortion.brown_conrady,
                    self.rs.distortion.modified_brown_conrady,
                ):
                    raise RuntimeError(
                        'Unsupported RealSense color distortion model: ' + str(intr.model)
                    )
                packet = dict(
                    stamp=color.get_timestamp() / 1000.0,
                    color=np.asanyarray(color.get_data()).copy(),
                    depth=np.asanyarray(depth.get_data()).copy(),
                    depth_scale=float(self.scale),
                    k=np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1.0]]),
                    distortion=np.array(intr.coeffs),
                    serial=self.serial,
                    width=intr.width,
                    height=intr.height,
                )
                with self.lock:
                    self.frames.append(packet)
                self.error = None
        except Exception as exc:
            if self.alive:
                self.error = 'REALSENSE_ERROR: ' + str(exc)

    def nearest(self, stamp, max_delta=0.12):
        with self.lock:
            frames = list(self.frames)
        if not frames:
            raise ValueError(self.error or 'WAITING_REALSENSE')
        p = min(frames, key=lambda f: abs(f['stamp'] - stamp))
        if abs(p['stamp'] - stamp) > max_delta:
            raise ValueError('REALSENSE_TIMESTAMP_MISMATCH')
        return p

    def close(self):
        self.alive = False
        self.thread.join(timeout=1.5)
        self.pipe.stop()
