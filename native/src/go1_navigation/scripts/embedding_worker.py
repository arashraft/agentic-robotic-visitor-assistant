#!/usr/bin/env python3
"""Read-only face/body worker. It has no motion publisher or robot SDK access."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import time
import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String
from std_srvs.srv import SetBool
from embedding_geometry import (
    image_array,
    camera_matrix,
    crop_box,
    owners,
    project,
    validate_transform,
)
from embedding_models import Models
from nav_common import NS
from model_lifecycle import ModelLifecycle


def ns(stamp):
    return int(stamp.sec) * 1000000000 + int(stamp.nanosec)


class Worker(Node):
    def __init__(self, args):
        super().__init__('people_embeddings')
        self.a = args
        self.images = deque(maxlen=12)
        self.info = None
        self.ready = False
        self.error = None
        self.request = None
        self.pending_image = None
        self.real = None
        self.calibration = None
        self.face_source_error = None
        self.models = None
        self.lifecycle = ModelLifecycle()
        self.future_kind = None
        self.status = self.create_publisher(String, NS + 'embedding_status', 1)
        self.result = self.create_publisher(String, NS + 'embedding_result', 10)
        self.create_subscription(Image, args.image_topic, self.image, qos_profile_sensor_data)
        self.create_subscription(
            CameraInfo, args.info_topic, self.camera_info, qos_profile_sensor_data
        )
        self.create_subscription(String, NS + 'embedding_request', self.receive, 1)
        self.create_service(SetBool, NS + 'embedding_enable', self.enable)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.drive_lifecycle()
        self.create_timer(0.05, self.poll)
        self.create_timer(0.5, self.report)

    def load(self):
        from embedding_models import load_models

        self.models = load_models(self.a.models)
        if self.a.face_source == 'realsense':
            try:
                from realsense_source import RealSenseSource

                self.calibration = json.loads(Path(self.a.calibration).read_text())
                validate_transform(self.calibration['zed_from_realsense'])
                self.real = RealSenseSource(self.calibration['serial'])
            except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                self.face_source_error = 'OPTIONAL_REALSENSE_UNAVAILABLE: ' + str(exc)
                self.get_logger().warning(
                    self.face_source_error + '; body recognition remains available'
                )
        return 'WARM'

    def unload(self):
        if self.models is not None and hasattr(self.models, 'close'):
            self.models.close()
        self.models = None
        if self.real is not None:
            self.real.close()
            self.real = None
        self.calibration = None
        self.face_source_error = None
        return 'COLD'

    def enable(self, request, response):
        self.lifecycle.request(request.data)
        if not request.data and self.pending_image is not None:
            self.reject(self.pending_image[0], 'MODEL_COOLING')
            self.pending_image = None
        self.drive_lifecycle()
        response.success = True
        response.message = json.dumps(
            dict(
                desired=self.lifecycle.desired,
                state=self.lifecycle.state,
                note='Accepted; wait for embedding_status WARM before capture',
            )
        )
        return response

    def drive_lifecycle(self):
        op = self.lifecycle.next_operation(
            self.future is not None or self.pending_image is not None
        )
        if op:
            self.ready = False
            self.error = None
            self.future_kind = op
            self.future = self.pool.submit(self.load if op == 'LOAD' else self.unload)

    def image(self, msg):
        self.images.append(msg)

    def camera_info(self, msg):
        self.info = msg

    def report(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        image_age = now - ns(self.images[-1].header.stamp) * 1e-9 if self.images else None
        state = self.lifecycle.state
        if self.ready and (image_age is None or image_age > 0.5):
            state = 'WAITING_ZED_RGB'
        if self.ready and self.info is None:
            state = 'WAITING_ZED_CAMERA_INFO'
        face_status = self.face_source_error
        if self.ready and self.real is not None and (self.real.error or not self.real.frames):
            face_status = self.real.error or 'WAITING_REALSENSE'
        self.status.publish(
            String(
                data=json.dumps(
                    dict(
                        state=state,
                        error=self.error,
                        source=self.a.face_source,
                        face_source_status=face_status,
                        image_age_s=image_age,
                        busy=self.request is not None or self.pending_image is not None,
                        model_key=getattr(getattr(self, 'models', None), 'model_key', None),
                        backend=getattr(getattr(self, 'models', None), 'backend', None),
                        network_seconds=getattr(getattr(self, 'models', None), 'timings', {}),
                        residency=self.lifecycle.state,
                        desired_warm=self.lifecycle.desired,
                        stamp_ns=self.get_clock().now().nanoseconds,
                    )
                )
            )
        )

    def reject(self, req, reason):
        self.result.publish(
            String(data=json.dumps(dict(request_id=req.get('request_id'), ok=False, reason=reason)))
        )

    def receive(self, msg):
        req = {}
        try:
            req = json.loads(msg.data)
            if not isinstance(req, dict):
                raise ValueError('INVALID_REQUEST')
            if not self.ready or not self.lifecycle.accepts_requests:
                raise ValueError('WORKER_NOT_READY')
            if self.future is not None or self.pending_image is not None:
                raise ValueError('WORKER_BUSY')
            if req.get('protocol') not in ('CAPTURE_V1', 'CAPTURE_V2'):
                raise ValueError('BAD_PROTOCOL')
            stamp = int(req['stamp_ns'])
            now = self.get_clock().now().nanoseconds
            if not -0.02 <= (now - stamp) * 1e-9 <= 0.4:
                raise ValueError('CAPTURE_REQUEST_STALE')
            # RGB and objects are independent DDS subscriptions. Wait briefly
            # for the matching image instead of failing their arrival-order race.
            self.pending_image = (req, time.monotonic())
            self.dispatch_image()
        except (ValueError, KeyError, TypeError) as exc:
            self.reject(req if isinstance(req, dict) else {}, str(exc))

    def dispatch_image(self):
        if self.pending_image is None:
            return
        req, started = self.pending_image
        stamp = int(req['stamp_ns'])
        image = (
            min(self.images, key=lambda m: abs(ns(m.header.stamp) - stamp)) if self.images else None
        )
        if image is None or self.info is None or abs(ns(image.header.stamp) - stamp) > 60000000:
            if time.monotonic() - started > 0.25:
                self.pending_image = None
                self.reject(req, 'RGB_OBJECT_TIME_MISMATCH')
            return
        self.pending_image = None
        if image.header.frame_id != self.info.header.frame_id:
            self.reject(req, 'RGB_INTRINSICS_FRAME_MISMATCH')
            return
        if (image.width, image.height) != (self.info.width, self.info.height):
            self.reject(req, 'RGB_INTRINSICS_SIZE_MISMATCH')
            return
        self.request = req
        self.future_kind = 'INFER'
        self.future = self.pool.submit(self.infer, req, image, self.info)

    def infer(self, req, msg, info):
        start = time.monotonic()
        image = image_array(msg)
        scale = float(req['box_scale'])
        if not 0.25 <= scale <= 1.0:
            raise ValueError('INVALID_OBJECT_IMAGE_SCALE')
        # Installed wrapper copies native SDK boxes without image downscaling.
        # The mission verifies these two live wrapper parameters before arming.
        boxes = [dict(id=b['id'], box=[float(x) * scale for x in b['box']]) for b in req['boxes']]
        selected = [b for b in boxes if b['id'] == req['target_id']]
        if len(selected) != 1:
            raise ValueError('SELECTED_BOX_AMBIGUOUS')
        target_box = selected[0]['box']
        x0, y0, x1, y1 = target_box
        area = max(1.0, (x1 - x0) * (y1 - y0))
        for other in boxes:
            if other['id'] == req['target_id']:
                continue
            a, b, c, d = other['box']
            overlap = max(0.0, min(x1, c) - max(x0, a)) * max(0.0, min(y1, d) - max(y0, b)) / area
            if overlap > 0.25:
                raise ValueError('TARGET_BODY_OCCLUDED_BY_ANOTHER_PERSON')
        body_crop = crop_box(image, target_box)
        body = self.models.body(body_crop)
        # Face availability, resolution, blur or a failed optional camera must
        # not discard a valid body. Association/calibration errors are reported.
        face = None
        face_stamp = None
        face_reason = 'NO_UNIQUE_ASSOCIATED_FACE'
        metrics = dict(
            body_pixels=[int(body_crop.shape[1]), int(body_crop.shape[0])],
            rgb_object_delta_ms=(ns(msg.header.stamp) - int(req['stamp_ns'])) * 1e-6,
        )
        try:
            face_image, rows, matches, face_stamp = self.associated_faces(
                req, msg, info, image, boxes, target_box
            )
            metrics.update(associated_faces=len(matches), detected_faces=len(rows))
            if len(matches) == 1:
                metrics['face_pixels'] = [float(x) for x in matches[0][2:4]]
                face, quality = self.models.face_with_metrics(face_image, matches[0])
                metrics['face_quality'] = quality
                face_reason = 'FACE_ACCEPTED'
        except (ValueError, TypeError, KeyError, RuntimeError, OSError, cv2.error) as exc:
            face = None
            face_reason = 'OPTIONAL_FACE_UNAVAILABLE: ' + str(exc)
        return dict(
            ok=True,
            request_id=req['request_id'],
            target_id=req['target_id'],
            stamp_ns=req['stamp_ns'],
            image_stamp_ns=ns(msg.header.stamp),
            face_stamp_s=face_stamp,
            face=face.tolist() if face is not None else None,
            body=body.tolist(),
            face_reason=face_reason,
            metrics=metrics,
            source=self.a.face_source,
            inference_s=time.monotonic() - start,
            backend=getattr(self.models, 'backend', 'UNKNOWN'),
            network_seconds=dict(getattr(self.models, 'timings', {})),
            models=self.models.manifest,
            model_key=self.models.model_key,
        )

    def associated_faces(self, req, msg, info, image, boxes, target_box):
        if self.a.face_source == 'zed':
            face_image = image
            rows = self.models.faces_in_box(face_image, target_box)
            matches = [
                row
                for row in rows
                if owners(float(row[0] + row[2] / 2), float(row[1] + row[3] / 2), boxes)
                == [req['target_id']]
            ]
            face_stamp = ns(msg.header.stamp) * 1e-9
        else:
            if self.real is None:
                raise ValueError(self.face_source_error or 'WAITING_REALSENSE')
            real = self.real.nearest(ns(msg.header.stamp) * 1e-9)
            cal = self.calibration
            k = camera_matrix(info)
            if cal['zed_frame'] != msg.header.frame_id or cal['zed_size'] != [
                msg.width,
                msg.height,
            ]:
                raise ValueError('CALIBRATION_ZED_STREAM_MISMATCH')
            if cal['rs_size'] != [real['width'], real['height']]:
                raise ValueError('CALIBRATION_REALSENSE_SIZE_MISMATCH')
            if not np.allclose(k, cal['zed_k'], atol=0.5):
                raise ValueError('CALIBRATION_ZED_INTRINSICS_CHANGED')
            if not np.allclose(real['k'], cal['rs_k'], atol=0.5):
                raise ValueError('CALIBRATION_REALSENSE_INTRINSICS_CHANGED')
            face_image = real['color']
            rows = self.models.faces(face_image)
            matches = []
            for row in rows:
                u, v = float(row[0] + row[2] / 2), float(row[1] + row[3] / 2)
                ix, iy = int(u), int(v)
                patch = (
                    real['depth'][max(0, iy - 3) : iy + 4, max(0, ix - 3) : ix + 4].astype(
                        np.float32
                    )
                    * real['depth_scale']
                )
                valid = patch[(patch > 0.25) & (patch < 6)]
                if len(valid) < 20:
                    continue
                depth = float(np.median(valid))
                xy = cv2.undistortPoints(
                    np.array([[[u, v]]], np.float64), real['k'], real['distortion']
                )[0, 0]
                point = [xy[0] * depth, xy[1] * depth, depth]
                p = project(point, cal['zed_from_realsense'], k)
                if p is not None and owners(p[0], p[1], boxes) == [req['target_id']]:
                    matches.append(row)
            face_stamp = real['stamp']
        return face_image, rows, matches, face_stamp

    def poll(self):
        self.dispatch_image()
        if self.future is None:
            self.drive_lifecycle()
            return
        if not self.future.done():
            return
        future = self.future
        kind = self.future_kind
        self.future = None
        self.future_kind = None
        try:
            result = future.result()
            if kind != 'INFER':
                self.lifecycle.completed()
                self.ready = self.lifecycle.accepts_requests
                self.error = None
                self.get_logger().info('EMBEDDING_MODELS_' + self.lifecycle.state)
            else:
                self.result.publish(String(data=json.dumps(result)))
        except Exception as exc:
            if kind != 'INFER':
                self.lifecycle.completed(str(exc))
                self.error = str(exc)
                self.ready = False
                self.get_logger().error('EMBEDDING_LIFECYCLE: ' + str(exc))
            else:
                self.result.publish(
                    String(
                        data=json.dumps(
                            dict(ok=False, request_id=self.request['request_id'], reason=str(exc))
                        )
                    )
                )
        finally:
            self.request = None
        self.drive_lifecycle()

    def close(self):
        # Destroy CUDA buffers on the worker's owning thread after outstanding inference.
        if getattr(self, 'closed', False):
            return
        self.closed = True
        try:
            self.pool.submit(self.unload).result()
        finally:
            self.pool.shutdown(wait=True, cancel_futures=True)


def main():
    root = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser()
    p.add_argument('--models', default=str(root / 'models'))
    p.add_argument('--face-source', choices=['zed', 'realsense'], default='zed')
    p.add_argument('--calibration', default=str(root / 'config/realsense_extrinsics.json'))
    p.add_argument('--image-topic', default='/zed/zed_node/rgb/color/rect/image')
    p.add_argument('--info-topic', default='/zed/zed_node/rgb/color/rect/camera_info')
    a = p.parse_args()
    lock = open('/tmp/go1_people_embeddings.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    node = None
    try:
        rclpy.init()
        node = Worker(a)
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        print('EMBEDDING_WORKER_STOPPED: ROS shutdown requested', flush=True)
    finally:
        try:
            if node is not None:
                node.close()
        finally:
            try:
                if node is not None:
                    node.destroy_node()
            finally:
                rclpy.try_shutdown()
                lock.close()


if __name__ == '__main__':
    main()
