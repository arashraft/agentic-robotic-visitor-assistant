"""Serial model lifecycle policy. Actual CUDA load/close stays on one worker.

The recognition bundle is one resource (body, detector, face). Future VLM/LLM
workers can expose the same enable/ready contract without putting them in the
navigation executor. Readiness is earned by completing real warmup inference.
"""


class ModelLifecycle:
    def __init__(self):
        self.desired = True
        self.state = 'COLD'
        self.error = None
        self.operation = None

    def request(self, enabled):
        self.desired = bool(enabled)
        if enabled and self.state == 'ERROR':
            self.state = 'COLD'
            self.error = None
        elif not enabled and self.state == 'ERROR':
            self.state = 'WARM'
            self.error = None

    def next_operation(self, busy):
        if self.operation or busy:
            return None
        if self.desired and self.state == 'COLD':
            op = 'LOAD'
            self.state = 'WARMING'
        elif not self.desired and self.state == 'WARM':
            op = 'UNLOAD'
            self.state = 'COOLING'
        else:
            return None
        self.operation = op
        return op

    def completed(self, error=None):
        op = self.operation
        self.operation = None
        self.error = error
        self.state = 'ERROR' if error else 'WARM' if op == 'LOAD' else 'COLD'

    @property
    def accepts_requests(self):
        return self.desired and self.state == 'WARM' and self.operation is None


class WarmDemand:
    """Keep models resident when idle_seconds is zero; otherwise use an idle timer.

    This is the mission's automatic demand only. The worker's explicit
    enable/ready service remains available for future interaction handoffs.
    """

    def __init__(self, idle_seconds):
        self.idle_seconds = idle_seconds
        self.idle_since = None

    def enabled(self, active, now):
        if self.idle_seconds == 0:
            self.idle_since = None
            return True
        if active:
            self.idle_since = None
            return True
        if self.idle_since is None:
            self.idle_since = now
        return now - self.idle_since < self.idle_seconds
