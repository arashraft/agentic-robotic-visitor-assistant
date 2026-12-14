import math
import json
from pathlib import Path
import tempfile
import unittest
from people_policy import (
    DEFAULTS,
    load_policy,
    MissionIntent,
    SearchPattern,
    MotionProfile,
    scale_command,
)
from people_directory import PeopleDirectory
from model_lifecycle import ModelLifecycle, WarmDemand


class PolicyTests(unittest.TestCase):
    def test_front_sweep_dwells_and_does_not_immediately_roam(self):
        p = SearchPattern(dict(DEFAULTS))
        p.restart(100)
        self.assertIsNone(p.turn((0, 0, 0), 100.5))
        self.assertIsNone(p.turn((0, 0, 0), 102))
        self.assertAlmostEqual(p.turn((0, 0, 0), 104), math.pi / 3)
        self.assertIsNone(p.reposition((0, 0, 0), [-1, 4, -2, 2], 120, 0.5))
        xy = p.reposition((0, 0, 0), [-1, 4, -2, 2], 145, 0.5)
        self.assertAlmostEqual(math.hypot(*xy), 0.5)
        self.assertIsNone(p.reposition((0, 0, 0), [-1, 4, -2, 2], 146, 0.5))

    def test_find_sweep_includes_rear_and_turn_chunks_are_bounded(self):
        p = SearchPattern(dict(DEFAULTS))
        p.restart(10, wide=True)
        self.assertIn(math.pi, p.angles())
        self.assertLessEqual(abs(p.turn((0, 0, -math.pi), 12)), math.pi / 3)

    def test_profile_reduces_all_axes_with_same_factor(self):
        before = (0.5, 0.2, 0.9)
        after = scale_command(before, 0.12, 0.30)
        self.assertLessEqual(math.hypot(*after[:2]), 0.12000001)
        self.assertAlmostEqual(after[0] / before[0], after[1] / before[1])
        self.assertAlmostEqual(after[1] / before[1], after[2] / before[2])
        self.assertEqual(scale_command((0, 0, 0), 0, 0), (0, 0, 0))

    def test_lease_bound_profile_cannot_be_changed_by_delayed_or_other_session_message(self):
        p = MotionProfile()
        p.reset('lease')
        msg = dict(
            protocol='PEOPLE_SPEED_V1',
            lease_id='lease',
            sequence=1,
            mode='SEARCH',
            linear=0.12,
            angular=0.3,
            stamp_ns=10000000000,
        )
        self.assertTrue(p.receive(msg, 10.1))
        self.assertEqual(p.apply((0.6, 0, 0)), (0.12, 0.0, 0.0))
        self.assertFalse(p.receive(dict(msg, sequence=2, lease_id='other', linear=0.6), 10.1))
        self.assertFalse(p.receive(dict(msg, sequence=2, linear=0.6), 11.0))
        self.assertFalse(p.receive(dict(msg, linear=0.6), 10.1))
        self.assertEqual(p.linear, 0.12)
        self.assertTrue(
            p.receive(dict(msg, sequence=2, mode='APPROACH', linear=0.6, angular=0.9), 10.1)
        )
        self.assertFalse(p.receive(msg, 10.1))
        self.assertEqual(p.linear, 0.6)

    def test_idle_models_cool_after_delay_then_resume_requests_warm_immediately(self):
        d = WarmDemand(45)
        self.assertTrue(d.enabled(False, 0))
        self.assertTrue(d.enabled(False, 44.9))
        self.assertFalse(d.enabled(False, 45))
        self.assertTrue(d.enabled(True, 45.1))

    def test_shipped_policy_keeps_loaded_models_through_long_hold_and_resume(self):
        root = Path(__file__).resolve().parents[1]
        policy = load_policy(root)
        self.assertEqual(policy['model_idle_s'], 0)
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(load_policy(d)['model_idle_s'], 0)
        demand = WarmDemand(policy['model_idle_s'])
        lifecycle = ModelLifecycle()
        self.assertEqual(lifecycle.next_operation(False), 'LOAD')
        lifecycle.completed()
        for active, now in (
            (True, 0),
            (False, 1),
            (False, 46),
            (False, 3600),
            (False, 86400 * 30),
            (True, 86400 * 30 + 1),
        ):
            lifecycle.request(demand.enabled(active, now))
            self.assertIsNone(lifecycle.next_operation(False))
            self.assertTrue(lifecycle.accepts_requests)

    def test_residency_policy_rejects_invalid_values_but_retains_optional_timer(self):
        with tempfile.TemporaryDirectory() as d:
            config = Path(d) / 'config'
            config.mkdir()
            path = config / 'people_behavior.json'
            for value in (False, True, -1, 1, 14.9, 301, '0', None):
                with self.subTest(value=value):
                    path.write_text(json.dumps(dict(model_idle_s=value)))
                    with self.assertRaises(ValueError):
                        load_policy(d)
            for value in (0, 0.0, 15, 45.0, 300):
                path.write_text(json.dumps(dict(model_idle_s=value)))
                self.assertEqual(load_policy(d)['model_idle_s'], value)

    def test_lifecycle_cannot_unload_under_inference_or_claim_warm_before_warmup(self):
        m = ModelLifecycle()
        self.assertFalse(m.accepts_requests)
        self.assertEqual(m.next_operation(False), 'LOAD')
        self.assertFalse(m.accepts_requests)
        m.completed()
        self.assertTrue(m.accepts_requests)
        m.request(False)
        self.assertFalse(m.accepts_requests)
        self.assertIsNone(m.next_operation(True))
        self.assertEqual(m.next_operation(False), 'UNLOAD')
        m.request(True)
        self.assertIsNone(m.next_operation(False))
        m.completed()
        self.assertEqual(m.state, 'COLD')
        self.assertEqual(m.next_operation(False), 'LOAD')
        m.completed()
        self.assertTrue(m.accepts_requests)

    def test_model_failure_does_not_repeatedly_reload_without_request(self):
        m = ModelLifecycle()
        m.next_operation(False)
        m.completed('no memory')
        self.assertIsNone(m.next_operation(False))
        m.request(True)
        self.assertEqual(m.next_operation(False), 'LOAD')

    def test_unload_error_also_waits_for_an_explicit_retry(self):
        m = ModelLifecycle()
        m.next_operation(False)
        m.completed()
        m.request(False)
        self.assertEqual(m.next_operation(False), 'UNLOAD')
        m.completed('close error')
        self.assertIsNone(m.next_operation(False))
        m.request(False)
        self.assertEqual(m.next_operation(False), 'UNLOAD')

    def test_find_completion_stops_and_preserves_result_for_orchestrator(self):
        i = MissionIntent()
        i.set('FIND', 'person_0001')
        i.reached('person_0001', (1, 0, 0.4))
        self.assertEqual(i.task, 'HOLD')
        self.assertEqual(i.outcome['person'], 'person_0001')
        i.set('DISCOVER')
        self.assertIsNone(i.outcome)

    def test_supervisor_labels_survive_but_old_world_locations_do_not(self):
        with tempfile.TemporaryDirectory() as d:
            p = PeopleDirectory(d)
            p.label('person_0001', {'person_0001'}, 'supervisor_1', 'One', 'Robotics')
            p.seen('person_0001', (1, 2), 10)
            with self.assertRaises(ValueError):
                p.label('person_0002', {'person_0002'}, 'supervisor_1')
            restored = PeopleDirectory(d)
            self.assertEqual(restored.labels['person_0001']['name'], 'One')
            self.assertFalse(restored.locations)


if __name__ == '__main__':
    unittest.main()
