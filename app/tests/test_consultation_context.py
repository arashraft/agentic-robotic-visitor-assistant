"""Run-derived regressions. Scripted decisions test execution, not LLM accuracy."""

import asyncio
import copy
import json
from pathlib import Path
import tempfile
import unittest

from fast_agent.engine import Engine
from fast_agent.knowledge import Knowledge
from fast_agent.model import GenerationError
from fast_agent.state import new_session, reset_topic
from robot_agent.dialogue import RobotEngine
from robot_agent.service import Bridge
from test_robot_bridge import proof, roster, Audio
from visitor_assistant_demo.visitor_names import VisitorBook
from visitor_assistant_demo.robot_dialogue import validate_proof

ROOT = Path(__file__).resolve().parents[1]


def technical(question='You know the number of layers of it?', doc='papers-caa-gmm'):
    return dict(
        user=question,
        request_text=question,
        query=question,
        documents=[doc],
        request_documents=[doc],
        anchor_documents=[doc],
        passages=[],
        related_requests=['No, I mean CAA GMM architecture.'],
        assistant='The supplied records do not specify the number of layers in CAA-GMM.',
    )


class SemanticStub:
    calls = 0
    name = 'SCRIPTED_NOT_LIVE'

    def __init__(
        self, act='SEND', question_id='SAVED', person='arash', doc='papers-caa-gmm', content='NONE'
    ):
        self.act = act
        self.content = content
        self.question_id = question_id
        self.person = person
        self.doc = doc
        self.events = []
        self.calls = 0
        self.contact_error = None
        self.reference = 'PREVIOUS_REQUEST' if question_id in ('SAVED', None) else 'NONE'
        self.topic_quote = 'C-V2X'

    async def generate(self, messages, schema, seconds, tokens=320, stage='answer'):
        self.calls += 1
        self.events.append(stage)
        if stage in ('select_reference', 'pending_reply'):
            reference = (
                self.reference
                if self.reference in schema['properties']['reference']['enum']
                else 'NONE'
            )
            return dict(
                act=self.act,
                content=self.content,
                reference=reference,
                detail=False,
                handoff_topic=self.topic_quote if self.question_id == 'CURRENT' else '',
            )
        if stage == 'select_contact':
            self.packet = json.loads(messages[0]['content'].split('\nCURRENT RECORDS:\n')[1])
            self.actions = schema['properties']['action']['enum']
            if self.contact_error:
                raise self.contact_error
            if self.question_id is None:
                return {'action': 'NONE'}
            for ident, choice in self.packet['supervisor_choices'].items():
                if (choice['question_id'], choice['person'], choice['document']) == (
                    self.question_id,
                    self.person,
                    self.doc,
                ):
                    action = ('ASK:' if self.act == 'SEND' else 'OFFER:') + ident
                    if action not in schema['properties']['action']['enum']:
                        action = 'OFFER:' + ident
                    return dict(action=action)
            raise AssertionError(
                'Requested scripted question/contact pair absent: '
                + str(self.packet['supervisor_choices'])
            )
        if stage == 'staff_confirmation':
            return {'kind': 'CONFIRM'}
        # A new ordinary topic can still be answered without inheriting a request.
        return {
            'action': 'NONE',
            'parts': [{'answer': 'A general explanation.', 'evidence': 'GENERAL'}],
        }


class ConsultationTests(unittest.IsolatedAsyncioTestCase):
    def session(self):
        s = new_session('Visitor', ['arash', 'fallah'])
        s['context'] = technical()
        return s

    async def test_recorded_send_none_routes_to_contact_and_preserves_question(self):
        m = SemanticStub()
        out = await Engine(m, Knowledge(ROOT)).turn(
            self.session(), 'Can you ask that question from a supervisor?'
        )
        self.assertEqual(m.events, ['select_reference', 'select_contact'])
        self.assertEqual(out['handoff'], 'ASK:arash')
        self.assertIsNotNone(out['receipt'])
        r = out['session']['requests'][0]
        self.assertIn('number of layers', r['question'])
        self.assertIn('CAA GMM', r['question'])
        self.assertNotIn('Lunabotics', r['question'])
        self.assertEqual(r['question_id'], 'SAVED')
        self.assertEqual(r['question_context']['question'], self.session()['context']['user'])
        self.assertEqual(r['visitor_words'], 'Can you ask that question from a supervisor?')
        self.assertNotIn('Yes, I can', out['answer'])

    async def test_recorded_more_details_keeps_caa_architecture_not_lunabotics(self):
        s = self.session()
        s['context'] = technical('I want to know the CAA GMM architecture.')
        m = SemanticStub()
        out = await Engine(m, Knowledge(ROOT)).turn(
            s, 'I want to know more details. Can you ask a supervisor?'
        )
        r = out['session']['requests'][0]
        self.assertEqual(r['documents'], ['papers-caa-gmm'])
        self.assertTrue(r['question'].startswith('I want to know the CAA GMM architecture.'))
        self.assertIn('more details', r['question'])
        saved_choices = [
            c for c in m.packet['supervisor_choices'].values() if c['question_id'] == 'SAVED'
        ]
        self.assertTrue(saved_choices)
        self.assertEqual({c['document'] for c in saved_choices}, {'papers-caa-gmm'})

    async def test_unbound_do_it_offers_saved_question_then_yes_sends_that_packet(self):
        m = SemanticStub(act='ACCEPT')
        engine = Engine(m, Knowledge(ROOT))
        first = await engine.turn(self.session(), 'Okay, do it then.')
        self.assertIsNone(first['receipt'])
        self.assertIsNotNone(first['session']['pending'])
        self.assertNotIn('pending question', first['answer'])
        self.assertTrue(all(not a.startswith('ASK:') for a in m.actions))
        question = first['session']['pending']['question']
        m.events = []
        second = await engine.turn(first['session'], 'Yes, please.')
        self.assertEqual(m.events, ['pending_reply'])
        self.assertIsNotNone(second['receipt'])
        self.assertEqual(second['session']['requests'][0]['question'], question)

    async def test_unbound_accept_cannot_send_even_if_model_invents_ask(self):
        class Bad(SemanticStub):
            async def generate(self, *args, **kwargs):
                out = await super().generate(*args, **kwargs)
                if 'action' in out:
                    out['action'] = out['action'].replace('OFFER:', 'ASK:')
                return out

        out = await Engine(Bad(act='ACCEPT'), Knowledge(ROOT)).turn(self.session(), 'Do it.')
        self.assertIsNone(out['receipt'])
        self.assertFalse(any(r['status'] == 'SUBMITTED' for r in out['session']['requests']))
        self.assertTrue(out['ready_for_next_turn'])

    async def test_explicit_new_subject_and_person_do_not_use_old_question(self):
        m = SemanticStub(question_id='CURRENT', person='fallah', doc='papers-markov-links')
        out = await Engine(m, Knowledge(ROOT)).turn(
            self.session(), 'Ask Dr. Fallah about C-V2X Markov channel modeling.'
        )
        r = out['session']['requests'][0]
        self.assertEqual(r['person'], 'fallah')
        self.assertEqual(r['question_id'], 'CURRENT')
        self.assertIn('C-V2X', r['question'])
        self.assertNotIn('CAA', r['question'])
        self.assertNotIn('number of layers', r['question'])

    async def test_unavailable_correct_supervisor_is_not_replaced_by_arash(self):
        s = self.session()
        s['available'] = ['arash']
        m = SemanticStub(question_id='CURRENT', person='fallah', doc='papers-markov-links')
        out = await Engine(m, Knowledge(ROOT)).turn(s, 'Ask Fallah about Markov modeling of C-V2X.')
        self.assertIsNone(out['receipt'])
        self.assertEqual(out['handoff'], 'UNAVAILABLE:fallah')
        self.assertNotIn('Arash', out['answer'])
        self.assertTrue(out['ready_for_next_turn'])

    async def test_no_reliable_choice_keeps_saved_question_for_next_attempt(self):
        m = SemanticStub(question_id=None)
        e = Engine(m, Knowledge(ROOT))
        s = self.session()
        # No established source anchor: do not default to the first search hit.
        s['context'].update(documents=[], request_documents=[], anchor_documents=[])
        a = await e.turn(s, 'Can you ask someone?')
        self.assertEqual(a['session']['context'], s['context'])
        self.assertIsNone(a['receipt'])
        m.question_id = 'SAVED'
        b = await e.turn(a['session'], 'Please ask Arash about that question.')
        self.assertIn('number of layers', b['session']['requests'][0]['question'])

    async def test_contact_timeout_keeps_question_and_next_attempt_can_succeed(self):
        m = SemanticStub()
        m.contact_error = TimeoutError('interrupted')
        e = Engine(m, Knowledge(ROOT))
        s = self.session()
        a = await e.turn(s, 'Ask a supervisor.')
        self.assertTrue(a['ready_for_next_turn'])
        self.assertEqual(a['session']['context'], s['context'])
        m.contact_error = None
        b = await e.turn(a['session'], 'Can you ask that question then?')
        self.assertIsNotNone(b['receipt'])
        self.assertIn('CAA GMM', b['session']['requests'][0]['question'])

    async def test_incomplete_contact_cannot_execute_a_partial_action(self):
        m = SemanticStub()
        m.contact_error = GenerationError('interrupted', '{"action":"ASK:H1"', True)
        out = await Engine(m, Knowledge(ROOT)).turn(self.session(), 'Ask a supervisor.')
        self.assertIsNone(out['receipt'])
        self.assertEqual(out['session']['requests'], [])

    async def test_recommendation_builds_real_pending_offer_with_saved_context(self):
        m = SemanticStub(act='RESPOND', content='CONTACT')
        s = self.session()
        out = await Engine(m, Knowledge(ROOT)).turn(s, 'Can someone answer that question?')
        self.assertIsNone(out['receipt'])
        self.assertIn('number of layers', out['session']['pending']['question'])
        self.assertIn('Would you like me to ask', out['answer'])

    async def test_reset_cannot_reuse_old_question(self):
        m = SemanticStub(question_id=None)
        s = reset_topic(self.session())
        events = []
        out = await Engine(
            m, Knowledge(ROOT), lambda event, **data: events.append((event, data))
        ).turn(s, 'Can you ask about that?')
        options = next(d['questions'] for event, d in events if event == 'consultation_candidates')
        self.assertNotIn('SAVED', options)
        self.assertIsNone(out['receipt'])

    async def test_no_prior_question_asks_for_question_without_internal_state_jargon(self):
        m = SemanticStub(act='ACCEPT')
        out = await Engine(m, Knowledge(ROOT)).turn(
            new_session('Visitor', ['arash']), 'Yes, do it.'
        )
        self.assertIsNone(out['receipt'])
        self.assertNotIn('pending', out['answer'])
        self.assertIn('What question', out['answer'])

    async def test_cancelling_one_question_does_not_end_visit(self):
        out = await Engine(SemanticStub(act='DECLINE'), Knowledge(ROOT)).turn(
            self.session(), 'Never mind, forget that question.'
        )
        self.assertFalse(out['session']['ended'])
        self.assertNotIn('pending', out['answer'])

    async def test_saved_record_cannot_change_after_context_changes(self):
        s = self.session()
        e = Engine(SemanticStub(), Knowledge(ROOT))
        out = await e.turn(s, 'Ask a supervisor.')
        original = out['session']['requests'][0]['question']
        s['context']['user'] = 'unrelated'
        out['session']['context']['request_text'] = 'another topic'
        self.assertEqual(out['session']['requests'][0]['question'], original)


class PhysicalQuestionTests(unittest.IsolatedAsyncioTestCase):
    async def test_actual_engine_packet_reaches_staff_then_returns_reply_after_ack(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            book = VisitorBook(root)
            audio = Audio()
            model = SemanticStub()
            book.visit('Maya', 'initial', 1.0, key=validate_proof(proof()))
            bridge = Bridge(
                RobotEngine(model, Knowledge(ROOT)), audio, book, validate_proof, root / 'sessions'
            )
            bridge.roster(roster())
            bridge.begin(proof())

            async def play(p):
                result = await bridge.say(bridge.c.outbox['remaining'], p)
                if result.get('playback_ok'):
                    bridge.acknowledge(dict(proof=p, outbox_id=result['outbox_id']))

            await play(proof())
            bridge.c.session['context'] = technical()
            await bridge.route('Can you ask that question from a supervisor?', proof())
            self.assertEqual(bridge.c.session['requests'], [])
            audio.result = dict(
                playback_ok=False, remaining_text=bridge.c.outbox['text'], error='USB_RECONNECT'
            )
            await play(proof())
            self.assertEqual(bridge.c.phase, 'VISITOR')
            audio.result = {'playback_ok': True}
            await play(proof())
            question = bridge.c.request()['question']
            self.assertIn('number of layers', question)

            def command(cmd, p):
                return bridge.command(
                    dict(
                        command=cmd,
                        session_id=bridge.c.session['id'],
                        task_id=bridge.c.data['active_request'],
                        proof=p,
                    )
                )

            staff = proof('person_0009', 2)
            command('supervisor', staff)
            self.assertIn(question, bridge.c.outbox['text'])
            self.assertNotIn('Lunabotics', bridge.c.outbox['text'])
            await play(staff)
            await bridge.route('I can send them the detailed layer configuration.', staff)
            await play(staff)
            await bridge.route('Yes, that is correct.', staff)
            await play(staff)
            command('visitor', proof(revision=3))
            await play(proof(revision=3))
            self.assertEqual(bridge.c.phase, 'VISITOR')
            self.assertEqual(bridge.c.session['requests'][0]['status'], 'DELIVERED')
            self.assertEqual(bridge.c.session['requests'][0]['question'], question)
            self.assertIn('detailed layer configuration', bridge.c.session['context']['assistant'])
            self.assertEqual(model.events.count('select_contact'), 1)
