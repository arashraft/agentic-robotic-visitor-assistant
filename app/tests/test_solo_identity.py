import copy
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import robot_fixture
from robot_agent import solo
from robot_agent.service import Bridge
from visitor_assistant_demo.visitor_names import VisitorBook
from visitor_assistant_demo.robot_dialogue import validate_proof
from test_robot_bridge import Audio, ScriptEngine, proof, roster


class IsolatedStorage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / 'production'
        self.run = self.root / 'run'
        self.gallery = self.source / 'data/people_gallery/gpu_example'
        self.gallery.mkdir(parents=True)
        (self.gallery / 'person_0009.npz').write_bytes(b'enrolled-supervisor-vectors')
        (self.gallery / 'directory.json').write_text('{"person_0009":{"name":"arash"}}')
        self.book = VisitorBook(self.source)
        self.book.visit('Alan', 'old', 1.0, key=validate_proof(proof('person_0009')))

    def test_copies_not_links_and_original_records_survive_adaptive_updates(self):
        before = solo.fingerprint(self.source)
        root = solo.prepare(self.source, self.run)
        original = self.gallery / 'person_0009.npz'
        copied = root / 'data/people_gallery/gpu_example/person_0009.npz'
        self.assertNotEqual(original.stat().st_ino, copied.stat().st_ino)
        self.assertFalse((root / 'data/visitor_assistant/visitor_names.json').exists())
        copied.write_bytes(b'only-private-views-changed')
        (copied.parent / 'person_0010.npz').write_bytes(b'private-new-visitor')
        VisitorBook(root).visit('Maya', 'solo', 2.0, key=validate_proof(proof('person_0009')))
        self.assertEqual(solo.fingerprint(self.source), before)
        self.assertTrue(solo.verify(self.source, self.run)['unchanged'])
        self.assertEqual(self.book.known(validate_proof(proof('person_0009')))['name'], 'Alan')

    def test_factory_is_scoped_and_restored_even_on_constructor_error(self):
        root = solo.prepare(self.source, self.run)
        calls = []
        module = types.ModuleType('recognition_profile')

        def factory(path, manifest):
            calls.append(Path(path))
            return types.SimpleNamespace(directory=Path(path) / 'data/people_gallery')

        module.gallery_for = factory
        with patch.dict(sys.modules, recognition_profile=module):
            with self.assertRaisesRegex(RuntimeError, 'constructor failed'):
                with solo.gallery_scope(root):
                    module.gallery_for(self.source, {})
                    raise RuntimeError('constructor failed')
            self.assertIs(module.gallery_for, factory)
        self.assertEqual(calls, [root])

    def test_rejects_symlink_gallery_instead_of_writing_through_it(self):
        (self.gallery / 'linked.npz').symlink_to(self.gallery / 'person_0009.npz')
        with self.assertRaises(ValueError):
            solo.prepare(self.source, self.run)
        self.assertFalse((self.run / 'solo_identity').exists())

    def test_worker_cannot_be_pointed_at_production_names(self):
        root = solo.prepare(self.source, self.run)
        self.assertEqual(solo.worker_root(self.run, root), root)
        with self.assertRaises(ValueError):
            solo.worker_root(self.run, self.source)

    def test_detects_external_enrollment_changes_without_restoring_over_them(self):
        solo.prepare(self.source, self.run)
        (self.gallery / 'person_0009.npz').write_bytes(b'explicit-new-enrollment')
        self.assertFalse(solo.verify(self.source, self.run)['unchanged'])
        self.assertEqual(
            (self.gallery / 'person_0009.npz').read_bytes(), b'explicit-new-enrollment'
        )


class SamePersonRoles(unittest.IsolatedAsyncioTestCase):
    async def test_same_gallery_key_plays_both_roles_without_name_binding_writes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            book = VisitorBook(root)
            p = proof('person_0009')
            book.visit('Alan', 'old', 1.0, key=validate_proof(p))
            before = book.path.read_bytes()
            engine = ScriptEngine()
            audio = Audio()
            bridge = Bridge(
                engine, audio, book, validate_proof, root / 'sessions', solo_name='Maya'
            )
            bridge.roster(roster())
            bridge.begin(p)
            self.assertIn('visitor, Maya', bridge.c.outbox['text'])
            self.assertNotIn('Alan', bridge.c.outbox['text'])

            async def play():
                pp = proof('person_0009')
                result = await bridge.say('ignored', pp)
                if result.get('playback_ok'):
                    bridge.acknowledge(dict(proof=pp, outbox_id=result['outbox_id']))

            def command(cmd):
                return bridge.command(
                    dict(
                        command=cmd,
                        session_id=bridge.c.session['id'],
                        task_id=bridge.c.data['active_request'],
                        proof=proof('person_0009'),
                    )
                )

            await play()
            engine.kind = 'ask'
            await bridge.route(
                'Please ask Arash about the layer count in CAA-GMM.', proof('person_0009')
            )
            await play()
            question = bridge.c.request()['question']
            command('supervisor')
            self.assertIn('now answer as Arash Raftari', bridge.c.outbox['text'])
            self.assertIn(question, bridge.c.outbox['text'])
            await play()
            await bridge.route('I will send the layer configuration.', proof('person_0009'))
            await play()
            await bridge.route('Yes, correct.', proof('person_0009'))
            await play()
            command('visitor')
            self.assertIn('back to the visitor, Maya', bridge.c.outbox['text'])
            audio.result = dict(
                playback_ok=False,
                error='USB_RECONNECT',
                remaining_text=bridge.c.outbox['remaining'],
            )
            await play()
            self.assertEqual(bridge.c.request()['status'], 'RECEIVED')
            audio.result = {'playback_ok': True}
            await play()
            self.assertEqual(bridge.c.phase, 'VISITOR')
            self.assertEqual(bridge.c.session['requests'][0]['status'], 'DELIVERED')
            self.assertEqual(bridge.c.session['name'], 'Maya')
            self.assertEqual(book.path.read_bytes(), before)
            self.assertFalse(bridge.c.data['solo_test']['distinct_people_verified'])

    async def test_solo_does_not_accept_a_different_supervisor_gallery(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            engine = ScriptEngine()
            audio = Audio()
            b = Bridge(
                engine,
                audio,
                VisitorBook(root),
                validate_proof,
                root / 'sessions',
                solo_name='Maya',
            )
            b.roster(roster())
            b.begin(proof('person_0009'))

            async def play():
                p = proof('person_0009')
                r = await b.say('ignored', p)
                b.acknowledge(dict(proof=p, outbox_id=r['outbox_id']))

            await play()
            engine.kind = 'ask'
            await b.route('Ask Arash.', proof('person_0009'))
            await play()
            with self.assertRaises(ValueError):
                b.command(
                    dict(
                        command='supervisor',
                        session_id=b.c.session['id'],
                        task_id=b.c.data['active_request'],
                        proof=proof('person_0010'),
                    )
                )
            self.assertEqual(b.c.phase, 'WAIT_SUPERVISOR')
