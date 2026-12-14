"""Mixed requests reproduce a wrong-recipient defect in the interrupted .

The interpreter outputs are explicit fixtures. These tests verify execution,
not the live language model's ability to produce those interpretations.
"""

import asyncio
import copy
import json
import unittest

from fast_agent.engine import Engine
from fast_agent.knowledge import Knowledge
from fast_agent.state import new_session
from fast_agent.model import GenerationError
from test_consultation_context import ROOT, SemanticStub, technical


class Mixed(SemanticStub):
    def __init__(
        self,
        act='ACCEPT',
        recipient='fallah',
        topic=None,
        answer_error=None,
        answer_action='NONE',
        cited=False,
    ):
        super().__init__(act=act, content='CONTENT')
        self.recipient = recipient
        self.topic = topic
        self.answer_error = answer_error
        self.answer_action = answer_action
        self.cited = cited
        self.answer_schema = None

    async def generate(self, messages, schema, seconds, tokens=0, stage='answer'):
        self.calls += 1
        self.events.append(stage)
        if stage in ('select_reference', 'pending_reply'):
            return dict(
                act=self.act,
                content=self.content,
                reference=(
                    'PREVIOUS_REQUEST'
                    if 'PREVIOUS_REQUEST' in schema['properties']['reference']['enum']
                    else 'NONE'
                ),
                detail=False,
                handoff_topic=self.topic,
                recipient=self.recipient,
            )
        if stage == 'select_contact':
            return {
                'action': next(a for a in schema['properties']['action']['enum'] if a != 'NONE')
            }
        self.answer_schema = schema
        if self.answer_error:
            raise self.answer_error
        evidence = 'GENERAL'
        if self.cited:
            packet = json.loads(messages[0]['content'].split('\nCURRENT INPUT:\n', 1)[1])
            evidence = [packet['sources'][0]['id']]
        return dict(
            action=self.answer_action,
            parts=[dict(answer='An additional explanation.', evidence=evidence)],
        )


class MixedRequests(unittest.IsolatedAsyncioTestCase):
    async def offered(self):
        s = new_session('Visitor', ['arash', 'fallah'])
        s['context'] = technical()
        out = await Engine(SemanticStub(act='RECOMMEND', content='CONTACT'), Knowledge(ROOT)).turn(
            s, 'Could Arash help answer that?'
        )
        self.assertEqual(out['session']['pending']['person'], 'arash')
        return out['session']

    async def execute(self, model, user, session=None, engine_class=Engine, deadline=12):
        s = session if session is not None else await self.offered()
        before = copy.deepcopy(s)
        out = await engine_class(model, Knowledge(ROOT), deadline=deadline).turn(s, user)
        self.assertEqual(s, before, 'The input session must not be mutated')
        self.assertIsNone(out['error'])
        self.assertTrue(out['ready_for_next_turn'])
        return before, out

    def assert_changed_recipient(self, before, out):
        self.assertIsNotNone(out['receipt'], out['answer'])
        self.assertEqual(out['receipt']['person'], 'fallah')
        self.assertNotEqual(out['receipt']['id'], before['pending']['id'])
        old = out['session']['requests'][0]
        self.assertEqual(old['status'], 'EXPIRED')
        self.assertEqual(old['question'], before['pending']['question'])
        self.assertEqual(
            out['session']['requests'][-1]['question_context']['question'],
            before['pending']['question_context']['question'],
        )

    async def test_changed_recipient_with_explanation_does_not_accept_old_task(self):
        for act in ('ACCEPT', 'SEND'):
            with self.subTest(act=act):
                m = Mixed(act)
                before, out = await self.execute(
                    m, 'Ask Fallah instead, and explain inverse kinematics.'
                )
                self.assert_changed_recipient(before, out)
                self.assertIn('additional explanation', out['answer'])
                self.assertEqual(m.answer_schema['properties']['action']['enum'], ['NONE'])
                self.assertIsNone(out['warning'])

    async def test_new_topic_with_explanation_does_not_send_old_question(self):
        for act in ('ACCEPT', 'SEND'):
            with self.subTest(act=act):
                m = Mixed(act, topic='C-V2X Markov channel modeling')
                before, out = await self.execute(
                    m,
                    'Ask Fallah about C-V2X Markov channel modeling instead, and explain inverse kinematics.',
                )
                self.assertEqual(out['receipt']['person'], 'fallah')
                self.assertNotEqual(out['receipt']['id'], before['pending']['id'])
                new = out['session']['requests'][-1]
                self.assertEqual(new['documents'], ['papers-markov-links'])
                self.assertNotIn('CAA', new['question'])
                self.assertNotIn('layers', new['question'])
                self.assertIn('additional explanation', out['answer'])

    async def test_same_recipient_approval_and_extra_question_reuse_exact_task(self):
        for act in ('ACCEPT', 'SEND'):
            with self.subTest(act=act):
                m = Mixed(act, recipient='arash')
                before, out = await self.execute(
                    m, 'Please ask him, and explain inverse kinematics.'
                )
                self.assertEqual(out['receipt']['id'], before['pending']['id'])
                self.assertEqual(
                    out['session']['requests'][0]['question'], before['pending']['question']
                )
                self.assertEqual(m.events, ['pending_reply', 'answer'])
                self.assertEqual(len(out['session']['requests']), 1)

    async def test_fresh_combined_request_binds_current_question(self):
        s = new_session('Visitor', ['arash', 'fallah'])
        m = Mixed('SEND', topic='C-V2X Markov channel modeling')
        _, out = await self.execute(
            m, 'Ask Fallah about C-V2X Markov channel modeling, and explain inverse kinematics.', s
        )
        self.assertEqual(out['receipt']['person'], 'fallah')
        self.assertEqual(out['session']['requests'][0]['question_id'], 'CURRENT')
        self.assertIn('additional explanation', out['answer'])

    async def test_unavailable_changed_recipient_is_not_replaced(self):
        s = await self.offered()
        s['available'] = ['arash']
        _, out = await self.execute(
            Mixed(), 'Ask Fallah instead, and explain inverse kinematics.', s
        )
        self.assertIsNone(out['receipt'])
        self.assertEqual(out['handoff'], 'UNAVAILABLE:fallah')
        self.assertFalse(any(r['status'] == 'SUBMITTED' for r in out['session']['requests']))
        self.assertIn('additional explanation', out['answer'])

    async def test_hallucinated_topic_cannot_override_explicit_recipient_change(self):
        before, out = await self.execute(
            Mixed(topic='invented subject'),
            'Please ask Fallah instead, and explain inverse kinematics.',
        )
        self.assert_changed_recipient(before, out)
        self.assertNotIn('invented subject', out['session']['requests'][-1]['question'])

    async def test_answer_failure_preserves_independently_prepared_contact(self):
        before, out = await self.execute(
            Mixed(answer_error=TimeoutError('extra answer timeout')),
            'Ask Fallah instead, and explain inverse kinematics.',
        )
        self.assert_changed_recipient(before, out)
        self.assertIn('ANSWER_INTERRUPTED', out['warning'])

    async def test_partial_extra_answer_cannot_cancel_or_alter_contact(self):
        error = GenerationError(
            'cut off',
            '{"parts":[{"answer":"An incomplete explanation.","evidence":"GENERAL"}],',
            True,
        )
        before, out = await self.execute(
            Mixed(answer_error=error), 'Ask Fallah instead, and explain inverse kinematics.'
        )
        self.assert_changed_recipient(before, out)
        self.assertTrue(out['partial'])

    async def test_overall_timeout_keeps_prepared_contact_exactly_once(self):
        class Slow(Engine):
            async def extra_answer(self, state):
                await asyncio.sleep(2)

        before, out = await self.execute(
            Mixed(),
            'Ask Fallah instead, and explain inverse kinematics.',
            engine_class=Slow,
            deadline=1,
        )
        self.assert_changed_recipient(before, out)
        self.assertEqual(sum(r['status'] == 'SUBMITTED' for r in out['session']['requests']), 1)
        self.assertIn('TURN_RECOVERY', out['warning'])

    async def test_answer_action_cannot_change_prepared_contact(self):
        before, out = await self.execute(
            Mixed(answer_action='ASK:H1'), 'Ask Fallah instead, and explain inverse kinematics.'
        )
        self.assert_changed_recipient(before, out)
        self.assertIn('INVALID_ACTION_DISCARDED', out['warning'])

    async def test_extra_answer_sources_do_not_overwrite_contact_sources(self):
        before, out = await self.execute(
            Mixed(cited=True), 'Ask Fallah instead, and explain inverse kinematics.'
        )
        self.assert_changed_recipient(before, out)
        self.assertTrue(out['sources'])
        self.assertTrue(all(i.startswith('A') for i in out['sources']))
        self.assertTrue(out['contact_sources'])
        self.assertTrue(all(i.startswith('S') for i in out['contact_sources']))
