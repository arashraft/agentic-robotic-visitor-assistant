import unittest

from native_log_check import assert_no_tf_thread_errors


class TFLogGateTests(unittest.TestCase):
    def test_healthy_startup_allowed(self):
        assert_no_tf_thread_errors(
            '[INFO] WAITING_FIRST_WORLD_MAP\n[INFO] NAV_READY\n'
            '[INFO] {"sensor_ok":true,"rigid_tf_lookup":"BUFFER_CORE_STATIC_V1"}'
        )

    def test_nav_ready_cannot_hide_actual_reported_error(self):
        with self.assertRaisesRegex(RuntimeError, 'Native TF threading regression'):
            assert_no_tf_thread_errors(
                '[INFO] NAV_READY\n'
                '[live_world-8] [ERROR] [tf2_buffer]: Do not call canTransform or '
                'lookupTransform with a timeout unless you are using another '
                'thread for populating data. Without a dedicated thread it '
                'will always timeout.\n[INFO] {"sensor_ok":true}'
            )

    def test_wrapped_thread_error_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'dedicated thread'):
            assert_no_tf_thread_errors(
                '[tf2_buffer] previous line truncated\n'
                'Without a dedicated thread it will always timeout.'
            )

    def test_unrelated_waiting_diagnostic_not_misclassified(self):
        assert_no_tf_thread_errors(
            '[INFO] WAITING_FRESH_CAPTURE\n'
            '[INFO] Waiting for a rigid camera transform during startup'
        )
