"""Reject TF threading regressions even when native map output looks healthy."""


def assert_no_tf_thread_errors(log_text):
    markers = (
        'Do not call canTransform or lookupTransform with a timeout',
        'Without a dedicated thread it will always timeout',
    )
    for line in log_text.splitlines():
        if any(marker in line for marker in markers):
            raise RuntimeError('Native TF threading regression: ' + line.strip())
