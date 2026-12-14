import copy
import json
from pathlib import Path
import tempfile
import time
import unittest
from types import SimpleNamespace
import robot_fixture
from visitor_assistant_demo.visitor_names import VisitorBook
from visitor_assistant_demo.robot_dialogue import validate_proof
from robot_agent.service import Bridge, PhysicalError
from robot_agent.dialogue import RobotEngine
from fast_agent.state import depart

PEOPLE = {'arash': {'name': 'Arash Raftari'}, 'fallah': {'name': 'Yaser Fallah'}}


def proof(person='person_0001', revision=1):
    return dict(
        protocol='STOPPED_GALLERY_V1',
        stopped=True,
        continuous=True,
        observed_unix_s=time.time(),
        person=person,
        model_key='a' * 64,
        record_created=100.0,
        track='7',
        nav_revision=revision,
    )


def roster():
    return [
        dict(
            id=k,
            name=PEOPLE[k]['name'],
            person=p,
            eligible=True,
            model_key='a' * 64,
            record_created=100.0,
        )
        for k, p in [('arash', 'person_0009'), ('fallah', 'person_0010')]
    ]


class ScriptModel:
    def __init__(self):
        self.value = {'kind': 'CONFIRM'}
        self.calls = []

    async def generate(self, *args):
        self.calls.append(args)
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


class ScriptEngine:
    def __init__(self):
        self.kb = SimpleNamespace(people=PEOPLE)
        self.model = ScriptModel()
        self.calls = 0
        self.kind = 'answer'
        self.error = None

    async def turn(self, session, text):
        self.calls += 1
        if self.error:
            raise self.error
        s = copy.deepcopy(session)
        receipt = None
        answer = 'An answer from the accepted engine.'
        if self.kind == 'ask':
            r = dict(
                id='request1',
                person='arash',
                name='Arash Raftari',
                question=text,
                status='OFFERED',
                documents=['papers-caa-gmm'],
            )
            messages = []
            receipt = RobotEngine.submit(r, s, text, messages)
            s['requests'].append(r)
            answer = ' '.join(messages)
        if self.kind == 'end':
            s = depart(s)
            answer = 'Goodbye.'
        s['history'].append(dict(user=text, assistant=answer, passages=[]))
        return dict(session=s, answer=answer, receipt=receipt)


class Audio:
    warm = True

    def __init__(self):
        self.calls = []
        self.result = {'playback_ok': True}

    async def request(self, op, *args, **kw):
        self.calls.append((op, kw))
        return copy.deepcopy(self.result)


class BridgeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.book = VisitorBook(self.root)
        self.book.visit('Maya', 'initial', 1.0, key=validate_proof(proof()))
        self.engine = ScriptEngine()
        self.audio = Audio()
        self.b = Bridge(self.engine, self.audio, self.book, validate_proof, self.root / 'sessions')
        self.b.roster(roster())
        self.b.begin(proof())
        await self.play()

    async def play(self, p=None):
        p = p or proof()
        r = await self.b.say(self.b.c.outbox['remaining'], p)
        if r.get('playback_ok'):
            self.b.acknowledge(dict(proof=p, outbox_id=r['outbox_id']))
        return r

    def command(self, cmd, p=None, **kw):
        return self.b.command(
            dict(
                command=cmd,
                session_id=self.b.c.session['id'],
                task_id=self.b.c.data['active_request'],
                proof=p,
                **kw,
            )
        )

    async def ask(self):
        self.engine.kind = 'ask'
        await self.b.route('Please ask Arash about CAA-GMM.', proof())
        await self.play()

    async def staff(self):
        await self.ask()
        self.command('supervisor', proof('person_0009', 2))
        await self.play(proof('person_0009', 2))

    async def ready_return(self):
        await self.staff()
        await self.b.route('We have not measured that yet.', proof('person_0009', 2))
        await self.play(proof('person_0009', 2))
        await self.b.route('Yes, exactly.', proof('person_0009', 2))
        await self.play(proof('person_0009', 2))

    async def test_full_exchange_real_reply_ack_at_original_visitor(self):
        await self.ready_return()
        self.assertEqual(self.b.c.phase, 'WAIT_VISITOR')
        self.command('visitor', proof(revision=3))
        self.assertIn('Arash Raftari said: We have not measured that yet.', self.b.c.outbox['text'])
        self.assertEqual(self.b.c.request()['status'], 'RECEIVED')
        await self.play(proof(revision=3))
        self.assertEqual(self.b.c.session['requests'][0]['status'], 'DELIVERED')
        self.assertEqual(self.b.c.session['context']['source'], 'CONFIRMED_HUMAN_SUPERVISOR_REPLY')
        self.assertEqual(self.engine.calls, 1)
        self.assertFalse(self.b.c.session['requests'][0]['acoustic_verified'])

    async def test_handoff_not_committed_before_ack_and_maps_gallery(self):
        self.engine.kind = 'ask'
        r = await self.b.route('Please ask Arash.', proof())
        self.assertEqual(r['answer']['robot_state']['selected']['person'], 'person_0009')
        said = await self.b.say(r['answer']['spoken'], proof())
        self.assertEqual(self.b.c.session['requests'], [])
        self.b.acknowledge(dict(proof=proof(), outbox_id=said['outbox_id']))
        self.assertEqual(self.b.c.phase, 'WAIT_SUPERVISOR')

    async def test_failed_playback_never_starts_trip(self):
        self.engine.kind = 'ask'
        await self.b.route('Please ask Arash.', proof())
        self.audio.result = dict(
            playback_ok=False, remaining_text='saved suffix', error='DEVICE_ERROR'
        )
        await self.play()
        self.assertEqual(self.b.c.phase, 'VISITOR')
        self.assertEqual(self.b.c.session['requests'], [])
        self.audio.result = dict(playback_ok=True)
        await self.play()
        self.assertEqual(self.engine.calls, 1)
        self.assertEqual(self.b.c.phase, 'WAIT_SUPERVISOR')

    async def test_wrong_supervisor_does_not_hear_question(self):
        await self.ask()
        n = len(self.audio.calls)
        with self.assertRaises(ValueError):
            self.command('supervisor', proof('person_0010', 2))
        self.assertEqual(len(self.audio.calls), n)
        self.assertIsNone(self.b.c.outbox)

    async def test_changed_supervisor_record_rejected(self):
        await self.ask()
        p = proof('person_0009', 2)
        p['record_created'] = 101
        with self.assertRaises(ValueError):
            self.command('supervisor', p)

    async def test_unavailable_supervisor_returns_without_fabrication(self):
        await self.ask()
        rows = roster()
        rows[0]['eligible'] = False
        self.b.roster(rows)
        self.command('supervisor', proof('person_0009', 2))
        self.assertEqual(self.b.c.phase, 'WAIT_VISITOR')
        self.command('visitor', proof(revision=3))
        self.assertIn('could not get a confirmed answer', self.b.c.outbox['text'])
        self.assertNotIn('reply', self.b.c.session['requests'][0])

    async def test_visitor_identity_generation_and_model_must_match(self):
        await self.ready_return()
        for changes in (
            {'person': 'person_0002'},
            {'record_created': 101},
            {'model_key': 'b' * 64},
        ):
            p = proof(revision=3)
            p.update(changes)
            with self.assertRaises(ValueError):
                self.command('visitor', p)

    async def test_stale_or_moving_target_never_records(self):
        for changes in (
            {'stopped': False},
            {'continuous': False},
            {'observed_unix_s': time.time() - 4},
        ):
            p = proof()
            p.update(changes)
            n = len(self.audio.calls)
            with self.assertRaises(ValueError):
                await self.b.operation(dict(op='listen', proof=p))
            self.assertEqual(len(self.audio.calls), n)

    async def test_wrong_session_task_never_authorizes_handoff(self):
        await self.ask()
        for sid, rid in [('other', 'request1'), (self.b.c.session['id'], 'other')]:
            with self.assertRaises(PhysicalError):
                self.b.command(
                    dict(
                        command='supervisor',
                        proof=proof('person_0009'),
                        session_id=sid,
                        task_id=rid,
                    )
                )

    async def test_no_confirmation_on_timeout(self):
        await self.staff()
        await self.b.route('Actual human reply.', proof('person_0009', 2))
        await self.play(proof('person_0009', 2))
        self.engine.model.value = TimeoutError('slow')
        await self.b.route('Mm.', proof('person_0009', 2))
        await self.play(proof('person_0009', 2))
        self.assertEqual(self.b.c.phase, 'STAFF_REPLY')
        self.assertNotIn('reply', self.b.c.request())

    async def test_staff_cancellation_returns_without_claiming_reply(self):
        await self.staff()
        await self.b.route('An answer.', proof('person_0009', 2))
        await self.play(proof('person_0009', 2))
        self.engine.model.value = {'kind': 'CANCEL'}
        await self.b.route('Withdraw that.', proof('person_0009', 2))
        self.assertEqual(self.b.c.phase, 'WAIT_VISITOR')
        self.command('visitor', proof(revision=3))
        self.assertIn('canceled', self.b.c.outbox['text'])
        self.assertNotIn('reply', self.b.c.session['requests'][0])

    async def test_confirmed_reply_survives_staff_leaving_before_ack(self):
        await self.staff()
        await self.b.route('Actual answer.', proof('person_0009', 2))
        await self.play(proof('person_0009', 2))
        await self.b.route('Confirmed.', proof('person_0009', 2))
        self.command('unavailable', reason='STAFF_LEFT')
        self.command('visitor', proof(revision=3))
        self.assertIn('Actual answer.', self.b.c.outbox['text'])

    async def test_final_reply_unplug_does_not_mark_delivered(self):
        await self.ready_return()
        self.command('visitor', proof(revision=3))
        self.audio.result = dict(
            playback_ok=False, remaining_text='that yet.', error='USB_RECONNECT'
        )
        await self.play(proof(revision=3))
        self.assertEqual(self.b.c.request()['status'], 'RECEIVED')
        self.audio.result = dict(playback_ok=True)
        await self.play(proof(revision=3))
        self.assertEqual(self.b.c.session['requests'][0]['status'], 'DELIVERED')

    async def test_late_ack_replays_without_commit(self):
        await self.b.route('Question', proof())
        r = await self.b.say('ignored', proof())
        self.b.played['at'] -= 4
        result = self.b.acknowledge(dict(proof=proof(), outbox_id=r['outbox_id']))
        self.assertTrue(result['replay'])
        self.assertIsNotNone(self.b.c.outbox)

    async def test_new_target_after_playback_cannot_ack(self):
        await self.b.route('Question', proof())
        r = await self.b.say('ignored', proof())
        with self.assertRaises(ValueError):
            self.b.acknowledge(dict(proof=proof('person_0002'), outbox_id=r['outbox_id']))
        self.assertIsNotNone(self.b.c.outbox)

    async def test_rejoin_replays_without_second_llm_call(self):
        await self.b.route('Question', proof())
        text = self.b.c.outbox['remaining']
        self.command('rejoin', proof(revision=4))
        self.assertEqual(self.b.c.outbox['remaining'], text)
        await self.play(proof(revision=4))
        self.assertEqual(self.engine.calls, 1)

    async def test_dialogue_timeout_next_question_works(self):
        self.engine.error = TimeoutError('slow')
        await self.b.route('Question', proof())
        self.assertIn('try another question', self.b.c.outbox['text'])
        await self.play()
        self.engine.error = None
        await self.b.route('Different question', proof())
        await self.play()
        self.assertEqual(self.b.c.phase, 'VISITOR')

    async def test_silence_keeps_session_without_model(self):
        before = self.b.c.session['id']
        r = await self.b.operation(dict(op='conversation_command', command='silence'))
        self.assertEqual(r['answer']['spoken'], '')
        self.assertEqual(self.engine.calls, 0)
        self.assertEqual(self.b.c.session['id'], before)

    async def test_end_drops_outbox_new_visit_is_clean(self):
        await self.b.route('Question', proof())
        sid = self.b.c.session['id']
        self.command('end', reason='VISITOR_LEFT_VIEW')
        self.assertTrue(self.b.c.session['ended'])
        self.assertIsNone(self.b.c.outbox)
        self.b.begin(proof(revision=4))
        self.assertNotEqual(sid, self.b.c.session['id'])
        self.assertEqual(self.b.c.session['history'], [])

    async def test_returning_name_keeps_profile_increments_visit(self):
        p = self.book.known(validate_proof(proof()))
        self.assertEqual(p['name'], 'Maya')
        self.assertEqual(p['visits'], 2)
        self.assertEqual(len(json.loads(self.book.path.read_text())['profiles']), 1)

    async def test_new_name_confirmation_saves_only_at_delivery(self):
        self.command('end')
        self.b.begin(proof('person_0003', 4))
        await self.play(proof('person_0003', 4))
        self.engine.model.value = {'act': 'NAME', 'name': 'Leila'}
        await self.b.route('My name is Leila.', proof('person_0003', 4))
        await self.play(proof('person_0003', 4))
        self.engine.model.value = {'act': 'ACCEPT', 'name': ''}
        await self.b.route('That is correct.', proof('person_0003', 4))
        self.assertIsNone(self.book.known(validate_proof(proof('person_0003', 4))))
        await self.play(proof('person_0003', 4))
        self.assertEqual(self.book.known(validate_proof(proof('person_0003', 4)))['name'], 'Leila')

    async def test_question_bypasses_introduction_whole_input_preserved(self):
        self.command('end')
        self.b.begin(proof('person_0003', 4))
        await self.play(proof('person_0003', 4))
        self.engine.model.value = {'act': 'CONTENT', 'name': ''}
        await self.b.route('What is CAA-GMM?', proof('person_0003', 4))
        await self.play(proof('person_0003', 4))
        self.assertEqual(self.b.c.session['history'][-1]['user'], 'What is CAA-GMM?')
        self.assertEqual(self.engine.calls, 1)

    async def test_acknowledgement_at_introduction_does_not_end_visit(self):
        self.command('end')
        self.b.begin(proof('person_0003', 4))
        await self.play(proof('person_0003', 4))
        self.engine.model.value = {'act': 'ACK', 'name': ''}
        await self.b.route('All right.', proof('person_0003', 4))
        self.assertEqual(self.b.c.outbox['text'], 'What would you like to ask?')
        await self.play(proof('person_0003', 4))
        self.assertFalse(self.b.c.session['ended'])
        self.assertEqual(self.b.c.phase, 'VISITOR')
        self.assertEqual(self.engine.calls, 0)

    async def test_unbound_name_acceptance_is_acknowledgement_not_consent(self):
        self.command('end')
        self.b.begin(proof('person_0003', 4))
        await self.play(proof('person_0003', 4))
        self.engine.model.value = {'act': 'ACCEPT', 'name': ''}
        await self.b.route('All right.', proof('person_0003', 4))
        await self.play(proof('person_0003', 4))
        self.assertFalse(self.b.c.session['ended'])
        self.assertEqual(self.engine.calls, 0)
        self.assertEqual(self.b.c.session['requests'], [])
        self.assertIsNone(self.book.known(validate_proof(proof('person_0003', 4))))

    async def test_last_spoken_prompt_commits_only_after_fresh_playback_ack(self):
        previous = self.b.c.session['last_spoken_prompt']
        await self.b.route('What is CAA-GMM?', proof())
        text = self.b.c.outbox['text']
        self.assertEqual(self.b.c.session['last_spoken_prompt'], previous)
        await self.play()
        self.assertEqual(self.b.c.session['last_spoken_prompt'], text)
