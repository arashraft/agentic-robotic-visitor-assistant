"""Read-only ZED scale discovery for standalone supervisor enrollment.

ZED image scale discovery. Read pub_resolution first: NATIVE does not require
pub_downscale_factor to be declared. Missing parameters never imply scale 1.
The capture client's existing overall readiness deadline remains in force.
"""

import math

RESOLUTION = 'general.pub_resolution'
DOWNSCALE = 'general.pub_downscale_factor'


class ZedScaleProbe:
    def __init__(self, client, request_type):
        self.client = client
        self.request_type = request_type
        self.pending = None
        self.parameter = RESOLUTION
        self.started = 0.0
        self.next_at = 0.0
        self.attempt = 0
        self.mode = None
        self.scale = None
        self.status = dict(state='WAITING_SERVICE', parameter=RESOLUTION)

    def close(self):
        future = self.pending
        self.pending = None
        if future is not None:
            self.client.remove_pending_request(future)
            if not future.done():
                future.cancel()

    def retry(self, now, detail):
        failed_parameter = self.parameter
        self.close()
        # Re-read the mode as well, in case the camera restarted meanwhile.
        self.parameter = RESOLUTION
        self.mode = None
        self.next_at = now + 1.0
        self.status = dict(
            state='WAITING_PARAMETER',
            parameter=failed_parameter,
            detail=detail,
            attempt=self.attempt,
        )

    def poll(self, now):
        if self.scale is not None:
            return self.scale
        if self.pending is not None:
            if not self.pending.done():
                if now - self.started >= 5.0:
                    self.retry(now, 'RESPONSE_TIMEOUT')
                return None
            future = self.pending
            self.pending = None
            try:
                values = list(future.result().values)
            except Exception as exc:
                self.retry(now, type(exc).__name__ + ': ' + str(exc))
                return None
            if len(values) != 1:
                self.retry(now, 'RESPONSE_COUNT_' + str(len(values)))
                return None
            value = values[0]
            if value.type == 0:
                self.retry(now, 'NOT_DECLARED_OR_NOT_SET')
                return None
            if self.parameter == RESOLUTION:
                if value.type != 4:
                    raise RuntimeError('ZED general.pub_resolution must be a string')
                self.mode = value.string_value.strip().upper()
                if self.mode == 'NATIVE':
                    self.scale = 1.0
                elif self.mode == 'CUSTOM':
                    self.parameter = DOWNSCALE
                else:
                    raise RuntimeError('Unsupported ZED general.pub_resolution: ' + self.mode)
            else:
                if (
                    value.type != 3
                    or not math.isfinite(value.double_value)
                    or not 1.0 <= value.double_value <= 4.0
                ):
                    raise RuntimeError(
                        'ZED CUSTOM requires general.pub_downscale_factor between 1.0 and 4.0'
                    )
                self.scale = 1.0 / value.double_value
            if self.scale is not None:
                self.status = dict(
                    state='VERIFIED', mode=self.mode, scale=self.scale, attempt=self.attempt
                )
                return self.scale
        if now < self.next_at:
            return None
        if not self.client.service_is_ready():
            self.status = dict(
                state='WAITING_SERVICE', parameter=self.parameter, attempt=self.attempt
            )
            return None
        request = self.request_type()
        request.names = [self.parameter]
        self.attempt += 1
        self.started = now
        try:
            self.pending = self.client.call_async(request)
        except Exception as exc:
            self.retry(now, type(exc).__name__ + ': ' + str(exc))
            return None
        self.status = dict(
            state='READING_PARAMETER', parameter=self.parameter, attempt=self.attempt
        )
        return None
