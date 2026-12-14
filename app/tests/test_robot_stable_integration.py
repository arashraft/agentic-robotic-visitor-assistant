"""Updated dialogue -> physical bridge -> mission flow, with simulated devices.

Navigation proofs, audio and model outputs are fixtures. The engine, transport,
state machine and exact request/reply propagation are the production classes.
"""

import copy
import unittest
from fast_agent.knowledge import Knowledge
from robot_agent.dialogue import RobotEngine, RobotModel
from test_dialogue_controls import CapturedDecision, CASES, ROOT, before
from test_robot_flow import MissionExchange


class IntegratedModel(CapturedDecision):
    async def generate(self, messages, schema, seconds, tokens=0, stage='answer'):
        if stage == 'staff_confirmation':
            self.calls += 1
            self.events.append(stage)
            return dict(kind='CONFIRM')
        if stage == 'answer':
            assert 'searches for the enrolled supervisor' in messages[0]['content']
            assert 'stationary spoken conversation' not in messages[0]['content']
        return await super().generate(messages, schema, seconds, tokens, stage)


class StableRobotIntegration(MissionExchange):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.model = IntegratedModel(10)
        self.engine = RobotEngine(RobotModel(self.model), Knowledge(ROOT))
        self.b.engine = self.engine
        self.b.c.session['context'] = copy.deepcopy(before(10)['context'])
        self.start_flow()

    async def test_updated_subject_and_send_reach_staff_then_original_visitor(self):
        await self.utterance(CASES[9]['user'])
        self.assertEqual(self.b.c.session['context']['request_documents'], ['papers-fscod'])
        self.assertEqual(self.p.navigation, [])
        self.model.number = 13
        await self.utterance(CASES[12]['user'])
        self.assertEqual(self.f.stage, 'FIND_STAFF')
        self.assertEqual(self.p.navigation, ['person_0009'])
        r = self.b.c.session['requests'][-1]
        rid = r['id']
        self.assertEqual(r['transport'], 'PHYSICAL_ROBOT')
        self.assertEqual(r['delivery_status'], 'QUEUED_FOR_SUPERVISOR')
        self.assertEqual(r['question_context']['question'], CASES[9]['user'])
        self.assertEqual(r['documents'], ['papers-fscod'])
        self.assertNotIn('Lunabotics', r['question'])
        self.p.arrived('person_0009')
        self.now += 0.1
        self.f.tick(self.now)
        await self.pump()
        self.assertEqual(self.b.c.phase, 'STAFF_REPLY')
        self.assertTrue(
            any(r['question'] in kw.get('text', '') for op, kw in self.audio.calls if op == 'say')
        )
        reply = 'I will check the implementation and meet the visitor at the booth.'
        await self.utterance(reply)
        self.assertEqual(self.b.c.phase, 'STAFF_CONFIRM')
        self.assertEqual(len(self.p.navigation), 1)
        await self.utterance('Yes, take that exact answer back.')
        self.assertEqual(self.f.stage, 'RETURN')
        self.assertEqual(self.p.navigation, ['person_0009', 'person_0001'])
        self.assertNotEqual(self.b.c.session['requests'][-1]['status'], 'DELIVERED')
        self.p.arrived('person_0001')
        self.now += 0.1
        self.f.tick(self.now)
        await self.pump()
        delivered = self.b.c.session['requests'][-1]
        self.assertEqual(delivered['id'], rid)
        self.assertEqual(delivered['reply'], reply)
        self.assertEqual(delivered['status'], 'DELIVERED')
        self.assertEqual(self.b.c.session['context']['source'], 'CONFIRMED_HUMAN_SUPERVISOR_REPLY')
        self.assertEqual(self.f.stage, 'VISITOR')

    async def test_new_question_preamble_starts_correct_physical_consultation(self):
        self.b.c.session['context'] = copy.deepcopy(before(3)['context'])
        self.model.number = 3
        self.model.contact = 'projects-lunabotics'
        await self.utterance(CASES[2]['user'])
        self.assertEqual(self.f.stage, 'FIND_STAFF')
        self.assertEqual(self.p.navigation, ['person_0009'])
        r = self.b.c.session['requests'][-1]
        self.assertEqual(r['documents'], ['projects-lunabotics'])
        self.assertIn('details of the excavation tools', r['question'])
        self.assertEqual(r['transport'], 'PHYSICAL_ROBOT')
        self.assertIsNone(self.b.c.session['pending'])

    async def test_decline_and_roster_query_preserve_subject_without_navigation(self):
        await self.utterance('Could Arash help answer that question?')
        self.assertIsNotNone(self.b.c.session['pending'])
        self.assertEqual(self.p.navigation, [])
        saved = copy.deepcopy(self.b.c.session['context'])
        await self.utterance('No thanks.')
        self.assertIsNone(self.b.c.session['pending'])
        self.assertEqual(self.p.navigation, [])
        self.assertEqual(self.b.c.session['context'], saved)
        calls = self.model.calls
        await self.utterance('Who is available as supervisor?')
        self.assertEqual(self.model.calls, calls)
        self.assertEqual(self.b.c.session['context'], saved)
        self.assertEqual(self.p.navigation, [])

    async def test_interrupted_departure_speech_does_not_start_trip_or_repeat_inference(self):
        self.model.number = 13
        self.audio.result = dict(playback_ok=False, error='USB', remaining_text='Saved suffix.')
        await self.utterance(CASES[12]['user'])
        self.assertEqual(self.f.stage, 'AUDIO_WAIT')
        self.assertEqual(self.p.navigation, [])
        calls = self.model.calls
        self.audio.result = dict(ready=True, playback_ok=True)
        self.now += 3
        self.p.stamp = int(self.now * 1e9)
        self.f.tick(self.now)
        await self.pump()
        self.assertEqual(self.f.stage, 'FIND_STAFF')
        self.assertEqual(self.model.calls, calls)
        self.assertEqual(self.p.navigation, ['person_0009'])


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        StableRobotIntegration(name)
        for name in StableRobotIntegration.__dict__
        if name.startswith('test_')
    )
