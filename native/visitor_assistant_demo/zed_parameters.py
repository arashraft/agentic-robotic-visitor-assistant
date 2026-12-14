"""Readiness and verified SDK-box scaling for both camera modes."""

import math

ZED_PARAMETERS = (
    'object_detection.od_enabled',
    'object_detection.enable_tracking',
    'object_detection.prediction_timeout',
    'general.pub_resolution',
    'general.pub_downscale_factor',
)


def parameter_scale(values):
    if len(values) not in (4, 5):
        raise ValueError('Incomplete ZED parameter response')
    enabled, tracking, prediction, resolution = values[:4]
    if enabled.type != 1 or not enabled.bool_value or tracking.type != 1 or not tracking.bool_value:
        raise ValueError(
            'ZED person detection and tracking must be enabled in the existing camera config'
        )
    if (
        prediction.type != 3
        or not math.isfinite(prediction.double_value)
        or abs(prediction.double_value) > 1e-9
    ):
        raise ValueError('ZED prediction_timeout must be 0.0 for observed gesture ownership')
    if resolution.type != 4:
        raise ValueError('Missing ZED pub_resolution')
    mode = resolution.string_value.upper()
    if mode == 'NATIVE':
        return 1.0
    if mode == 'CUSTOM' and len(values) == 5:
        downscale = values[4]
        if downscale.type == 3 and 1.0 <= downscale.double_value <= 4.0:
            return 1.0 / downscale.double_value
    raise ValueError('Unsupported ZED publish resolution/downscale setting')


class ZedParameterProbe:
    """Readiness is separate from service discovery; never guess box scaling.

    Humble can return an empty list for the whole GetParameters request when
    even one name is undeclared. Query names individually so a persistent
    incompatibility identifies the exact missing setting. Retry reads only;
    the caller's overall startup deadline remains in force.
    """

    def __init__(self, client, request_type):
        self.client = client
        self.request_type = request_type
        self.pending = {}
        self.started = 0.0
        self.next_at = 0.0
        self.attempt = 0
        self.scale = None
        self.status = dict(state='WAITING_CAMERA_FRAMES', attempt=0)

    def poll(self, now, frames_ready):
        if self.scale is not None:
            return self.scale
        if self.pending:
            if not all(f.done() for f in self.pending.values()) and now - self.started < 5.0:
                return None
            found = {}
            unavailable = {}
            for name, future in self.pending.items():
                if not future.done():
                    self.client.remove_pending_request(future)
                    future.cancel()
                    unavailable[name] = 'RESPONSE_TIMEOUT'
                    continue
                try:
                    response = future.result()
                    values = list(response.values)
                    if len(values) != 1:
                        unavailable[name] = 'RESPONSE_COUNT_' + str(len(values))
                    elif values[0].type == 0:
                        unavailable[name] = 'NOT_SET'
                    else:
                        found[name] = values[0]
                except Exception as exc:
                    unavailable[name] = type(exc).__name__ + ': ' + str(exc)
            self.pending = {}
            self.next_at = now + 1.0
            required = list(ZED_PARAMETERS[:4])
            resolution = found.get(ZED_PARAMETERS[3])
            if (
                resolution is not None
                and resolution.type == 4
                and resolution.string_value.upper() == 'CUSTOM'
            ):
                required.append(ZED_PARAMETERS[4])
            missing = [name for name in required if name not in found]
            if not missing:
                try:
                    self.scale = parameter_scale([found[name] for name in required])
                except ValueError as exc:
                    raise RuntimeError('ZED parameter validation failed: ' + str(exc)) from exc
                self.status = dict(state='VERIFIED', attempt=self.attempt, scale=self.scale)
                return self.scale
            self.status = dict(
                state='WAITING_ZED_PARAMETERS',
                attempt=self.attempt,
                missing={name: unavailable.get(name, 'NO_VALUE') for name in missing},
            )
        if not frames_ready:
            self.status = dict(self.status, state='WAITING_CAMERA_FRAMES')
            return None
        if now < self.next_at:
            return None
        if not self.client.service_is_ready():
            self.status = dict(self.status, state='WAITING_ZED_PARAMETER_SERVICE')
            return None
        self.attempt += 1
        self.started = now
        for name in ZED_PARAMETERS:
            request = self.request_type()
            request.names = [name]
            self.pending[name] = self.client.call_async(request)
        self.status = dict(self.status, state='READING_ZED_PARAMETERS', attempt=self.attempt)
        return None

    def close(self):
        for future in self.pending.values():
            self.client.remove_pending_request(future)
            if not future.done():
                future.cancel()
        self.pending = {}
