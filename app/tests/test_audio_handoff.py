import copy
import json
from pathlib import Path
import tempfile
import unittest
from audio_agent.controller import Controller
from audio_agent.dialogue import AudioEngine, AudioModel, classify_confirmation

PEOPLE = {'arash': {'name': 'Arash Raftari'}, 'fallah': {'name': 'Dr. Yaser Fallah'}}


def delivered(c):
    return c.playback({'playback_ok': True}, c.outbox['id'])


def queued(c, person='arash', question='Does CAA-GMM work for drone trajectory prediction?'):
    s = copy.deepcopy(c.session)
    r = dict(
        id='request1',
        person=person,
        name=PEOPLE[person]['name'],
        question=question,
        status='SUBMITTED',
        delivery_status='QUEUED_FOR_SUPERVISOR',
        documents=['papers-caa-gmm'],
    )
    s['requests'].append(r)
    c.accept_turn(
        dict(
            answer='I will ask ' + r['name'] + '.',
            session=s,
            receipt=dict(id=r['id'], person=person),
            handoff='ASK:' + person,
        )
    )
    return r


def ready_staff():
    c = Controller('Maya', ['arash', 'fallah'], PEOPLE)
    queued(c)
    delivered(c)
    c.staff_arrived('arash')
    delivered(c)
    return c


class Handoff(unittest.TestCase):
    def test_exact_question_and_selected_person_reach_staff(self):
        c = Controller('Maya', ['arash', 'fallah'], PEOPLE)
        r = queued(c)
        self.assertFalse(c.session['requests'])
        delivered(c)
        self.assertEqual(c.phase, 'WAIT_SUPERVISOR')
        with self.assertRaises(ValueError):
            c.staff_arrived('fallah')
        self.assertIsNone(c.outbox)
        c.staff_arrived('arash')
        self.assertIn(r['question'], c.outbox['text'])
        self.assertEqual(c.request()['delivery_status'], 'QUEUED_FOR_SUPERVISOR')
        delivered(c)
        self.assertEqual(c.request()['delivery_status'], 'QUESTION_PLAYED_TO_SUPERVISOR')
        self.assertEqual(c.phase, 'STAFF_REPLY')

    def test_complete_actual_reply_is_attributed_and_only_committed_after_playback(self):
        c = ready_staff()
        c.staff_reply('We have not tested it on drones; ask about a research collaboration.')
        self.assertNotIn('reply', c.request())
        delivered(c)
        c.staff_confirmation('CONFIRM', 'Yes, that is correct.')
        self.assertEqual(c.request()['status'], 'RECEIVED')
        self.assertEqual(c.request()['speaker_identity'], 'OPERATOR_ASSERTED')
        delivered(c)
        c.visitor_arrived()
        self.assertTrue(c.outbox['text'].startswith('Arash Raftari said:'))
        self.assertNotIn('Simulated', c.outbox['text'])
        self.assertEqual(c.request()['status'], 'RECEIVED')
        delivered(c)
        self.assertEqual(c.session['requests'][0]['status'], 'DELIVERED')
        self.assertEqual(c.session['context']['source'], 'CONFIRMED_HUMAN_SUPERVISOR_REPLY')
        self.assertEqual(c.phase, 'VISITOR')

    def test_unplug_on_announcement_retries_saved_candidate_not_new_request(self):
        c = Controller('Maya', ['arash'], PEOPLE)
        queued(c)
        box = copy.deepcopy(c.outbox)
        c.playback(
            dict(playback_ok=False, error='DEVICE_LOST', remaining_text='ask Arash.'), box['id']
        )
        self.assertEqual(c.outbox['id'], box['id'])
        self.assertEqual(c.outbox['remaining'], 'ask Arash.')
        self.assertEqual(c.session['requests'], [])
        delivered(c)
        self.assertEqual(len(c.session['requests']), 1)
        c.playback(dict(playback_ok=True), box['id'])
        self.assertEqual(len(c.session['requests']), 1)

    def test_unplug_during_staff_question_keeps_wait_phase(self):
        c = Controller('Maya', ['arash'], PEOPLE)
        queued(c)
        delivered(c)
        c.staff_arrived('arash')
        c.playback(dict(playback_ok=False), c.outbox['id'])
        self.assertEqual(c.phase, 'WAIT_SUPERVISOR')
        with self.assertRaises(ValueError):
            c.staff_reply('A reply before the question')
        delivered(c)
        self.assertEqual(c.phase, 'STAFF_REPLY')

    def test_unplug_on_final_reply_does_not_lose_or_duplicate_reply(self):
        c = ready_staff()
        c.staff_reply('Use a small validation dataset first.')
        delivered(c)
        c.staff_confirmation('CONFIRM', '/confirm', operator=True)
        delivered(c)
        c.visitor_arrived()
        rid = c.request()['id']
        bid = c.outbox['id']
        c.playback(dict(playback_ok=False, remaining_text='validation dataset first.'), bid)
        self.assertEqual(c.request()['status'], 'RECEIVED')
        self.assertEqual(c.phase, 'WAIT_VISITOR')
        delivered(c)
        self.assertEqual(c.session['requests'][0]['id'], rid)
        self.assertEqual(
            sum(h['user'] == '[confirmed supervisor reply]' for h in c.session['history']), 1
        )
        self.assertFalse(c.playback(dict(playback_ok=True), bid))

    def test_readback_correction_keeps_verbatim_reply(self):
        c = ready_staff()
        c.staff_reply('We use three layers.')
        delivered(c)
        c.staff_confirmation('REPLACE', 'Actually, it has four layers.')
        self.assertEqual(c.data['draft_reply'], 'Actually, it has four layers.')
        self.assertNotIn('reply', c.request())
        delivered(c)
        c.staff_confirmation('APPEND', 'And that refers to the encoder only.')
        self.assertIn('four layers. And that refers', c.data['draft_reply'])
        self.assertNotIn('reply', c.request())

    def test_unclear_confirmation_never_becomes_approval(self):
        c = ready_staff()
        c.staff_reply('We need to check.')
        delivered(c)
        c.staff_confirmation('RETRY', 'Hmm, thanks.')
        self.assertNotIn('reply', c.request())
        delivered(c)
        self.assertEqual(c.phase, 'STAFF_REPLY')

    def test_confirmation_requires_completed_readback(self):
        c = ready_staff()
        c.staff_reply('Some answer.')
        with self.assertRaises(ValueError):
            c.staff_confirmation('CONFIRM')

    def test_unavailable_person_is_not_silently_replaced(self):
        c = Controller('Maya', ['arash'], PEOPLE)
        queued(c, 'fallah')
        delivered(c)
        with self.assertRaises(ValueError):
            c.staff_arrived('fallah')
        with self.assertRaises(ValueError):
            c.staff_arrived('arash')

    def test_departure_stops_and_keeps_request_archive(self):
        c = ready_staff()
        rid = c.request()['id']
        c.depart()
        self.assertEqual(c.phase, 'WAIT_NEW')
        self.assertTrue(c.session['ended'])
        self.assertIsNone(c.outbox)
        self.assertEqual(c.session['requests'][0]['id'], rid)
        self.assertEqual(c.data['events'][-1]['event'], 'SEARCH_READY')
        self.assertFalse(c.data['events'][-1]['movement_requested'])

    def test_resuming_readback_requires_operator_identification_again(self):
        c = ready_staff()
        c.staff_reply('Answer to retain.')
        restored = Controller('', [], PEOPLE, c.data)
        restored.resume_role_check()
        self.assertEqual(restored.phase, 'WAIT_SUPERVISOR')
        self.assertTrue(restored.data['paused'])
        restored.staff_arrived('arash')
        self.assertIn('Answer to retain.', restored.outbox['text'])
        delivered(restored)
        self.assertEqual(restored.phase, 'STAFF_CONFIRM')

    def test_resuming_confirmed_reply_during_ack_waits_for_visitor(self):
        c = ready_staff()
        c.staff_reply('Confirmed answer.')
        delivered(c)
        c.staff_confirmation('CONFIRM', 'Yes.')
        restored = Controller('', [], PEOPLE, c.data)
        restored.resume_role_check()
        self.assertEqual(restored.phase, 'WAIT_VISITOR')
        restored.visitor_arrived()
        self.assertIn('Confirmed answer.', restored.outbox['text'])

    def test_save_load_preserves_outbox_and_exact_request(self):
        c = Controller('Maya', ['arash'], PEOPLE)
        queued(c)
        delivered(c)
        with tempfile.TemporaryDirectory() as td:
            c.save(td)
            saved = json.loads((Path(td) / 'last_session.json').read_text())
            c2 = Controller('', [], PEOPLE, saved)
        self.assertEqual(c2.request(), c.request())
        self.assertEqual(c2.status(), c.status())

    def test_declined_offer_does_not_trigger_staff_exchange(self):
        c = Controller('Maya', ['arash'], PEOPLE)
        c.accept_turn(
            dict(answer='Okay, I will not send it.', session=copy.deepcopy(c.session), receipt=None)
        )
        delivered(c)
        self.assertEqual(c.phase, 'VISITOR')
        self.assertIsNone(c.data['active_request'])

    def test_cancel_at_supervisor_returns_to_visitor_without_fake_answer(self):
        c = ready_staff()
        c.cancel_handoff()
        self.assertEqual(c.phase, 'WAIT_VISITOR')
        c.visitor_arrived()
        delivered(c)
        self.assertEqual(c.phase, 'VISITOR')
        self.assertNotIn('reply', c.session['requests'][0])

    def test_invalid_receipt_does_not_queue(self):
        c = Controller('', ['arash'], PEOPLE)
        with self.assertRaises(ValueError):
            c.accept_turn(dict(answer='Done', session=c.session, receipt={'id': 'bad'}))
        self.assertIsNone(c.outbox)

    def test_cancel_announcement_before_request_commits_never_starts_handoff(self):
        c = Controller('Maya', ['arash'], PEOPLE)
        queued(c)
        original = c.outbox['id']
        c.cancel_handoff()
        delivered(c)
        self.assertEqual(c.phase, 'VISITOR')
        self.assertIsNone(c.data['active_request'])
        self.assertEqual(c.session['requests'][0]['status'], 'CANCELED')
        self.assertFalse(c.playback(dict(playback_ok=True), original))

    def test_cancel_pending_offer_never_sends_it(self):
        from test_engine import offered

        c = Controller('Maya', ['arash'], PEOPLE)
        c.data['session'] = offered()
        c.cancel_handoff()
        delivered(c)
        self.assertEqual(c.session['requests'][0]['status'], 'CANCELED')
        self.assertIsNone(c.session['pending'])
        self.assertEqual(c.phase, 'VISITOR')


class LanguageAdapter(unittest.IsolatedAsyncioTestCase):
    async def test_same_model_new_delivery_context(self):
        class Model:
            async def generate(self, messages, schema, seconds, tokens, stage):
                self.messages = messages
                return {'parts': []}

        model = Model()
        adapter = AudioModel(model)
        original = [
            dict(
                role='system',
                content='Only supervisor delivery is simulated in this console; the lab itself is not a simulation.',
            )
        ]
        await adapter.generate(original, {}, 12, 280, 'answer')
        self.assertIn('stationary spoken conversation', model.messages[0]['content'])
        self.assertIn('simulated', original[0]['content'])

    async def test_confirmation_only_classifies_no_rewriting(self):
        class Model:
            async def generate(self, *args):
                self.args = args
                return dict(kind='CONFIRM')

        m = Model()
        result = await classify_confirmation(m, 'Actual answer.', 'Yes, exactly.')
        self.assertEqual(result, 'CONFIRM')
        self.assertEqual(m.args[2], 6)
        self.assertEqual(m.args[3], 24)

    async def test_bad_confirmation_is_not_approval(self):
        class Model:
            async def generate(self, *args):
                return dict(kind='Sure')

        with self.assertRaises(ValueError):
            await classify_confirmation(Model(), 'Actual answer.', 'Yes')

    def test_real_receipt_does_not_claim_contact_or_simulated_reply(self):
        record = dict(id='r', person='arash', name='Arash')
        messages = []
        receipt = AudioEngine.submit(record, dict(available=['arash']), 'Please ask', messages)
        self.assertEqual(receipt['status'], 'QUEUED_FOR_SUPERVISOR')
        self.assertEqual(record['delivery_status'], 'QUEUED_FOR_SUPERVISOR')
        self.assertNotIn('/reply', ' '.join(messages))
        self.assertNotIn('simulat', ' '.join(messages))
