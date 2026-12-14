import ast
import copy
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('GO1_TEST_BASE', HERE.parent))
sys.path[:0] = [str(HERE), str(ROOT / 'src/go1_navigation/scripts')]
from core import (
    Roster,
    FileTransaction,
    Continuity,
    CaptureInterrupted,
    association,
    commit,
    make_pose,
    confirmation,
    spelling,
    propose_name,
    atomic_json,
)
from recognition_gallery import RecognitionGallery
from recognition_profile import PROFILES
from people_core import normalized
from people_directory import PeopleDirectory
from voice_client import yes_no, resolve_spoken_name, capture_views


class FakeVoice:
    def __init__(self, heard):
        self.heard = iter(heard)
        self.spoken = []

    def say(self, text, check=lambda: None):
        check()
        self.spoken.append(text)

    def listen(self, mode='name', check=lambda: None):
        check()
        return next(self.heard)


class Names(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.r = Roster(self.root)
        self.r.add('arash', 'Arash Raftari', ['Arash'])
        self.r.add('hossein', 'Hossein Maghsoumi', ['Hossein'])

    def tearDown(self):
        self.tmp.cleanup()

    def test_name_only_schema(self):
        self.assertNotIn('expertise', self.r.names_path.read_text())
        self.assertEqual(Roster(self.root).names, self.r.names)

    def test_fuzzy_only_proposes(self):
        c, reason = propose_name('my name is Arash Raftary', self.r.names['people'])
        self.assertEqual(c['id'], 'arash')
        self.assertIn('CONFIRMATION', reason)

    def test_no_arbitrary_closest_for_unrelated(self):
        self.assertIsNone(propose_name('totally different identity', self.r.names['people'])[0])

    def test_same_alias_is_ambiguous(self):
        self.r.add('arash2', 'Arash Other', ['Arash'])
        self.assertEqual(propose_name('Arash', self.r.names['people'])[1], 'AMBIGUOUS_NAME')

    def test_spelling(self):
        self.assertEqual(spelling('A, R, A, S, H.'), 'arash')
        self.assertEqual(spelling('alpha romeo alpha sierra hotel'), 'arash')
        self.assertEqual(propose_name('A R A S H', self.r.names['people'], True)[0]['id'], 'arash')
        self.assertEqual(spelling('I guess it is Arash'), '')
        self.assertEqual(propose_name('Arash', self.r.names['people'], True)[0]['id'], 'arash')

    def test_confirmation_conservative(self):
        self.assertTrue(confirmation('Yes, that is correct.'))
        self.assertFalse(confirmation('No.'))
        for phrase in ('', 'yes no', 'not yes', 'yes but wrong name', 'maybe', 'I think so'):
            self.assertIsNone(confirmation(phrase))

    def test_reject_then_spell_and_confirm(self):
        v = FakeVoice(['Arash', 'no', 'H O S S E I N', 'yes correct'])
        self.assertEqual(resolve_spoken_name(v, self.r), 'hossein')

    def test_low_confidence_yes_never_saves(self):
        v = FakeVoice(['', '', ''])
        self.assertFalse(yes_no(v, 'Confirm?'))

    def test_finish_requires_confirmation(self):
        self.assertIsNone(resolve_spoken_name(FakeVoice(['finish', 'yes']), self.r))

    def test_unicode_and_shell_characters_are_data(self):
        self.r.add('anne', 'Anne $(ignored) O’Neil', ['Anne'])
        self.assertEqual(Roster(self.root).require('anne')['name'], 'Anne $(ignored) O’Neil')

    def test_bound_rename_rejected(self):
        self.r.bindings['people']['arash'] = dict(person='person_0001')
        with self.assertRaises(ValueError):
            self.r.add('arash', 'Someone else')

    def test_more_than_two_supervisors(self):
        for i in range(10):
            self.r.add('supervisor_' + str(i), 'Supervisor ' + str(i))
        self.assertEqual(len(self.r.names['people']), 12)

    def test_canonical_name_duplicates_rejected(self):
        with self.assertRaises(ValueError):
            self.r.add('duplicate', 'Dr. Arash Raftari')


class ContinuityTests(unittest.TestCase):
    def test_brief_missing_does_not_bind_someone_new(self):
        c = Continuity()
        c.lock('a', 1.0)
        c.update([], 2, 1.4)
        c.check(1.5)
        c.update(['b'], 3, 1.6)
        with self.assertRaises(CaptureInterrupted):
            c.check(1.6)

    def test_second_person_latches_failure(self):
        c = Continuity()
        c.lock('a', 1.0)
        c.update(['a', 'b'], 2, 1.1)
        c.update(['a'], 3, 1.2)
        with self.assertRaises(CaptureInterrupted):
            c.check(1.2)

    def test_stream_loss_latches(self):
        c = Continuity()
        c.lock('a', 1.0)
        with self.assertRaises(CaptureInterrupted):
            c.check(2.1)

    def test_repeated_frame_does_not_refresh(self):
        c = Continuity()
        c.lock('a', 1.0)
        c.update(['a'], 100, 1.1)
        c.update(['a'], 100, 1.9)
        with self.assertRaises(CaptureInterrupted):
            c.check(2.2)


class GalleryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.r = Roster(self.root)
        self.r.add('arash', 'Arash Raftari', ['Arash'])
        self.r.add('hossein', 'Hossein Maghsoumi')
        self.r.start_session('run1')
        self.book = self.open_book()

    def tearDown(self):
        self.tmp.cleanup()

    def open_book(self):
        return RecognitionGallery(
            self.root / 'data/people_gallery/gpu_test', 'a' * 64, 4, 4, dict(PROFILES['gpu'])
        )

    def pose(self, label='front', body=(1, 0, 0, 0), face=None, start=1000000000):
        return make_pose(
            [
                dict(
                    body=list(body),
                    face=list(face) if face is not None else None,
                    image_stamp_ns=start + i * 300000000,
                    face_stamp_s=(start + i * 300000000) * 1e-9,
                    stamp_ns=start + i * 300000000,
                )
                for i in range(3)
            ],
            self.book,
            label,
        )

    def views(self):
        return [
            self.pose(),
            self.pose('right', (0.8, 0.6, 0, 0), start=3_000_000_000),
            self.pose('left', (0.8, -0.6, 0, 0), start=5_000_000_000),
            self.pose('front_check', start=7_000_000_000),
        ]

    def save(self, views=None):
        return commit(
            self.book, self.r, 'arash', views or self.views(), 'run1', self.r.fingerprint(), True
        )

    def test_multiple_poses_one_record(self):
        result = self.save()
        loaded = self.open_book()
        self.assertEqual(len(loaded.records), 1)
        self.assertEqual(result['body_views'], 3)
        self.assertFalse(loaded.load_errors)
        for pose in self.views():
            self.assertEqual(loaded.recognition_candidate(pose['body'])['index'], 0)

    def test_names_and_vectors_shared_with_main_console(self):
        result = self.save()
        directory = PeopleDirectory(self.book.directory)
        label = directory.snapshot(self.open_book().records, 0)[0]
        self.assertEqual(label['role'], 'supervisor')
        self.assertEqual(label['name'], 'Arash Raftari')
        self.assertEqual(result['person'], label['person'])

    def test_reenrollment_updates_same_person(self):
        first = self.save()
        second = self.save()
        self.assertEqual(first['person'], second['person'])
        self.assertEqual(len(self.open_book().records), 1)

    def test_confirm_required(self):
        with self.assertRaises(ValueError):
            commit(self.book, self.r, 'arash', self.views(), 'run1', self.r.fingerprint(), False)
        self.assertEqual(len(self.open_book().records), 0)

    def test_roster_changed_rejects(self):
        fingerprint = self.r.fingerprint()
        self.r.add('other', 'Other Name')
        with self.assertRaises(ValueError):
            commit(self.book, self.r, 'arash', self.views(), 'run1', fingerprint, True)

    def test_other_supervisor_identity_conflict(self):
        self.save()
        with self.assertRaises(ValueError):
            commit(self.book, self.r, 'hossein', self.views(), 'run1', self.r.fingerprint(), True)

    def test_previously_unnamed_existing_gallery_reused(self):
        self.book.save_record(None, normalized([1, 0, 0, 0]), 1.0, [0, 0], {})
        result = self.save()
        self.assertFalse(result['new_record'])
        self.assertEqual(len(self.book.records), 1)

    def test_unrelated_pose_matches_conflicting_record(self):
        self.book.save_record(None, normalized([1, 0, 0, 0]), 1.0, [0, 0], {})
        self.book.save_record(None, normalized([0, 0, 1, 0]), 1.0, [0, 0], {})
        views = [self.pose(), self.pose('right', (0, 0, 1, 0))]
        with self.assertRaises(ValueError):
            association(self.book, self.r, 'arash', views)

    def test_distinct_rgb_required(self):
        s = dict(body=[1, 0, 0, 0], image_stamp_ns=1, face=None)
        with self.assertRaises(ValueError):
            make_pose([s, s, s], self.book, 'front')

    def test_front_return_must_agree(self):
        views = self.views()
        views[-1] = self.pose('front_check', (0, 0, 1, 0))
        with self.assertRaises(ValueError):
            self.save(views)

    def test_face_optional_and_repeated_face_not_counted(self):
        samples = [
            dict(
                body=[1, 0, 0, 0], face=[1, 0, 0, 0], image_stamp_ns=i * 300000000, face_stamp_s=1.0
            )
            for i in range(3)
        ]
        pose = make_pose(samples, self.book, 'front')
        self.assertIsNone(pose['face'])
        self.assertEqual(pose['face_samples'], 0)

    def test_consistent_front_faces_saved(self):
        result = self.save([self.pose(face=(1, 0, 0, 0))])
        self.assertEqual(result['face_views'], 1)

    def test_unstable_body_rejected(self):
        samples = [
            dict(body=np.eye(4)[i].tolist(), face=None, image_stamp_ns=i * 300000000)
            for i in range(3)
        ]
        with self.assertRaises(ValueError):
            make_pose(samples, self.book, 'front')

    def test_presence_same_run_and_compatible_model(self):
        self.save()
        rows = self.r.snapshot(self.book, 'run1')
        self.assertTrue(rows[0]['eligible'])
        self.assertFalse(rows[1]['eligible'])
        self.assertFalse(self.r.snapshot(self.book, 'run2')[0]['eligible'])
        self.book.model_key = 'b' * 64
        self.assertEqual(self.r.snapshot(self.book, 'run1')[0]['binding_status'], 'MODEL_CHANGED')

    def test_supervisor_template_does_not_expire(self):
        self.save()
        self.book.records[0]['created'] = time.time() - 8000
        self.assertEqual(self.r.snapshot(self.book, 'run1')[0]['binding_status'], 'READY')

    def test_failed_roster_write_rolls_back_gallery(self):
        original = atomic_json

        def fail(path, value):
            if Path(path) == self.r.bindings_path:
                raise OSError('disk error')
            return original(path, value)

        with patch('core.atomic_json', side_effect=fail):
            with self.assertRaises(OSError):
                self.save()
        self.assertEqual(len(self.open_book().records), 0)
        self.assertEqual(self.r.bindings['people'], {})

    def test_failed_update_restores_existing_bytes(self):
        self.save()
        path = self.book.directory / 'person_0001.npz'
        before = path.read_bytes()
        original = atomic_json

        def fail(path, value):
            if Path(path) == self.r.session_path:
                raise OSError('disk error')
            return original(path, value)

        with patch('core.atomic_json', side_effect=fail):
            with self.assertRaises(OSError):
                self.save()
        self.assertEqual(path.read_bytes(), before)

    def test_pending_transaction_requires_explicit_recovery(self):
        p = self.root / 'data/example.txt'
        p.write_text('old')
        txn = FileTransaction(self.root)
        txn.begin([p])
        p.write_text('partial')
        with self.assertRaises(RuntimeError):
            FileTransaction(self.root)
        self.assertTrue(FileTransaction.recover(self.root))
        self.assertEqual(p.read_text(), 'old')

    def test_metadata_has_no_claim_of_measured_pose_or_verified_identity(self):
        self.save()
        r = self.open_book().records[0]
        self.assertFalse(r['metadata']['identity_verified'])
        self.assertFalse(r['metadata']['supervisor_enrollment']['poses'][0]['orientation_verified'])


class SeparationTests(unittest.TestCase):
    def test_no_motion_publishers_or_navigation_actions(self):
        text = (HERE / 'capture_ros.py').read_text()
        self.assertNotIn('ActionClient', text)
        self.assertNotIn('Twist', text)
        self.assertEqual(text.count('create_publisher('), 1)
        self.assertIn("NS + 'embedding_request'", text)
        self.assertNotIn('create_service(', text)

    def test_python310_syntax(self):
        for p in HERE.glob('*.py'):
            ast.parse(p.read_text(), filename=p.name, feature_version=(3, 10))

    def test_no_llm_or_expertise_at_registration(self):
        text = (HERE / 'audio_worker.py').read_text()
        self.assertNotIn('LocalLLM(', text)
        self.assertNotIn('ollama', text)
        self.assertIn("device='cuda'", text)
        self.assertIn('local_files_only=True', text)


class ReadOnlyGuardTests(unittest.TestCase):
    def setUp(self):
        # Exercise the exact pure function without importing unavailable hosted ROS.
        tree = ast.parse((HERE / 'capture_ros.py').read_text())
        function = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'stationary_status'
        )
        scope = dict(math=math)
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'capture_ros.py', 'exec'), scope)
        self.gate = scope['stationary_status']
        self.guard = dict(armed=False, status_stamp_ns=10_000_000_000)
        self.driver = dict(
            body_stationary=True,
            posture_ready=True,
            fault='',
            state_age_s=0.01,
            vx_sent=0.0,
            vy_sent=0.0,
            wz_sent=0.0,
        )

    def check(self):
        return self.gate(self.guard, 10.0, self.driver, 10.0, 10.1, 10_100_000_000)

    def test_stationary_disarmed_allowed(self):
        self.assertIsNone(self.check())

    def test_armed_never_enrolls(self):
        self.guard['armed'] = True
        self.assertEqual(self.check(), 'CLOSE_MOTION_CONSOLE_FIRST')

    def test_motion_commands_block(self):
        for field in ('vx_sent', 'vy_sent', 'wz_sent'):
            with self.subTest(field=field):
                self.driver[field] = 0.01
                self.assertEqual(self.check(), 'ROBOT_COMMAND_NOT_ZERO')
                self.driver[field] = 0.0

    def test_stale_driver_blocks(self):
        self.driver['state_age_s'] = 0.8
        self.assertEqual(self.check(), 'WAIT_FRESH_TELEMETRY')

    def test_invalid_numbers_block(self):
        self.driver['vx_sent'] = float('nan')
        self.assertEqual(self.check(), 'ROBOT_COMMAND_NOT_ZERO')

    def test_posture_not_ready_blocks(self):
        self.driver['posture_ready'] = False
        self.assertEqual(self.check(), 'WAIT_READY_STANDING_ROBOT')

    def test_callback_and_source_age_both_checked(self):
        self.assertEqual(
            self.gate(self.guard, 1.0, self.driver, 10.0, 10.1, 10_100_000_000),
            'WAIT_FRESH_DRIVER_AND_GUARD',
        )
        self.guard['status_stamp_ns'] = 9_000_000_000
        self.assertEqual(self.check(), 'WAIT_FRESH_GUARD_TIMESTAMP')


if __name__ == '__main__':
    unittest.main()
