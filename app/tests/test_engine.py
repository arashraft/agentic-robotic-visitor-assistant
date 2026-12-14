import asyncio
import copy
import json
from pathlib import Path
import unittest
from fast_agent.engine import Engine
from fast_agent.knowledge import Knowledge
from fast_agent.model import GenerationError
from fast_agent.parts import complete_parts, recover_parts
from fast_agent.state import new_session, reset_topic, reply, depart
from fast_agent.live_checks import evaluate

ROOT = Path(__file__).resolve().parents[1]


def decision(purpose='ANSWER', reference='NONE', decision='NONE', has_content=True):
    """Migrate historical scripted fixture labels, NOT used by runtime.

    New regression tests use the actual four-field model contract directly.
    These older tests still exercise state/transport invariants, not inference.
    """
    if purpose == 'END':
        if decision == 'ACCEPT':
            return dict(act='INVALID', content='NONE', reference=reference, detail=False)
        return dict(act='END', content='NONE', reference='NONE', detail=False)
    act = (
        decision
        if decision in ('ACCEPT', 'DECLINE', 'DISCUSS')
        else ('HOLD' if not has_content else 'RESPOND')
    )
    if decision not in ('ACCEPT', 'DECLINE', 'DISCUSS', 'NONE'):
        act = 'INVALID'
    return dict(
        act=act,
        content=(
            {'ANSWER': 'LAB', 'CONTACT': 'CONTACT', 'GENERAL': 'GENERAL'}.get(purpose, purpose)
            if has_content
            else 'NONE'
        ),
        reference=reference,
        detail=False,
    )


def part(text='CAA-GMM uses attention.', kind='LAB', ids=None):
    return dict(
        kind=kind, text=text, sources=(['S1'] if kind == 'LAB' else []) if ids is None else ids
    )


def wire_part(p):
    return dict(evidence=p['sources'] if p['kind'] == 'LAB' else p['kind'], text=p['text'])


def answer(
    text='CAA-GMM uses attention.',
    kind='LAB',
    ids=None,
    handoff='NONE',
    end=False,
    parts=None,
    contact_ids=None,
):
    action = handoff.replace(':arash', ':H1').replace(':fallah', ':H2')
    if contact_ids is not None:
        action = 'OFFER:INVALID'
    return dict(
        action=action,
        parts=[wire_part(p) for p in (parts if parts is not None else [part(text, kind, ids)])],
        visit_end=end,
    )


class FakeModel:
    name = 'scripted_fixture'
    recovery = None

    def __init__(self, callback=None):
        self.calls = 0
        self.events = []
        self.callback = callback

    async def generate(self, messages, schema, seconds, tokens=320, stage='answer'):
        self.calls += 1
        self.events.append(dict(stage=stage, messages=messages, schema=schema))
        out = (
            await self.callback(stage, messages, schema)
            if self.callback
            else (decision() if stage in ('select_reference', 'pending_reply') else answer())
        )
        # Historical fixtures which supplied only an answer now explicitly
        # simulate a preceding ordinary-content decision. No live model result
        # passes through this adapter.
        if stage == 'select_reference' and isinstance(out, dict) and 'parts' in out:
            if out.get('action', '').startswith('ASK:'):
                # These historical cases contain a pure contact instruction.
                # Supply the current interpreter contract, including its topic;
                # the fixture is not evidence of live language interpretation.
                return dict(
                    act='SEND',
                    content='NONE',
                    reference='NONE',
                    detail=False,
                    handoff_topic=messages[-1]['content'],
                    recipient='NONE',
                )
            return dict(act='RESPOND', content='LAB', reference='NONE', detail=False)
        if stage == 'answer' and isinstance(out, dict) and 'parts' in out and 'coverage' not in out:
            kinds = [p.get('evidence') for p in out['parts']]
            coverage = (
                'MISSING'
                if kinds and all(k == 'UNKNOWN' for k in kinds)
                else (
                    'GENERAL'
                    if kinds and all(k == 'GENERAL' for k in kinds)
                    else ('SOCIAL' if kinds and all(k == 'SOCIAL' for k in kinds) else 'SUPPORTED')
                )
            )
            out = dict(out, coverage=coverage)
        return out


class FixedKB:
    people = {'arash': {'name': 'Dr. Arash Raftari'}, 'fallah': {'name': 'Dr. Yaser Fallah'}}

    def __init__(self):
        self.searches = []

    def entities(self, text):
        return ['papers-caa-gmm'] if 'caa-gmm' in text.casefold() else []

    def topic_names(self, docs):
        return [dict(document=d, title='CAA-GMM') for d in docs]

    async def search(self, query, focus_documents=None, original_query=None, strict_focus=False):
        self.searches.append(query)
        return dict(
            mode='FIXTURE',
            seconds=0,
            original_query=original_query or query,
            focus_documents=focus_documents or self.entities(query),
            sources=[
                dict(
                    id='S1',
                    passage_id='papers-caa-gmm:p1',
                    document='papers-caa-gmm',
                    title='CAA-GMM',
                    text='CAA-GMM uses attention.',
                    contacts=['arash', 'fallah'],
                    authority=[],
                    origin='CURRENT_QUERY',
                )
            ],
        )

    def options(self, sources, available):
        return {
            p: dict(
                person=p,
                name=v['name'],
                available=p in available,
                evidence=[
                    dict(
                        source_id='S1',
                        document='papers-caa-gmm',
                        title='CAA-GMM',
                        authority=[],
                        origin='CURRENT_QUERY',
                    )
                ],
            )
            for p, v in self.people.items()
        }

    handoff_choices = Knowledge.handoff_choices

    def prompt_sources(self, sources):
        return sources


def context():
    return dict(
        user='CAA-GMM details',
        query='CAA-GMM details',
        assistant='CAA-GMM uses attention.',
        passages=['papers-caa-gmm:p1'],
        documents=['papers-caa-gmm'],
    )


def offered():
    s = new_session('Visitor', ['arash', 'fallah'])
    s['context'] = context()
    r = dict(
        id='existing',
        person='arash',
        name='Dr. Arash Raftari',
        question='How many layers does CAA-GMM have?',
        visitor_words='Who should I ask about its layer count?',
        discussion=[],
        documents=['papers-caa-gmm'],
        status='OFFERED',
        offer_text='Would you like me to ask Dr. Arash Raftari about the layer count?',
    )
    s['pending'] = copy.deepcopy(r)
    s['requests'].append(r)
    return s


class EngineTests(unittest.IsolatedAsyncioTestCase):
    async def test_first_turn_interprets_before_answer_and_keeps_user_words(self):
        m = FakeModel()
        s = new_session('A', [])
        user = 'CAA-GMM details'
        out = await Engine(m, FixedKB()).turn(s, user)
        self.assertIsNone(out['error'])
        self.assertEqual(m.calls, 2)
        self.assertEqual(m.events[-1]['messages'][-1], dict(role='user', content=user))
        self.assertEqual(s['history'], [])

    async def test_resolves_before_search_not_after_answer(self):
        async def cb(stage, messages, schema):
            if stage == 'select_reference':
                return decision(purpose='ANSWER', reference='TOPIC_1')
            return answer()

        s = new_session('A', [])
        s['context'] = context()
        k = FixedKB()
        m = FakeModel(cb)
        out = await Engine(m, k).turn(s, 'what is the network architecture it used?')
        self.assertIsNone(out['error'])
        self.assertEqual(
            k.searches,
            [
                'what is the network architecture it used?\nReferenced subject: CAA-GMM\nReferenced visitor request: CAA-GMM details'
            ],
        )
        self.assertEqual([x['stage'] for x in m.events], ['select_reference', 'answer'])
        self.assertEqual(out['session']['context']['documents'], ['papers-caa-gmm'])
        self.assertEqual(
            m.events[-1]['messages'][-1]['content'], 'what is the network architecture it used?'
        )

    async def test_explicit_document_still_gets_turn_interpretation(self):
        s = new_session('A', [])
        s['context'] = dict(
            user='Old robotics question',
            assistant='Lunabotics',
            documents=['projects-lunabotics'],
            passages=[],
        )
        m = FakeModel()
        out = await Engine(m, FixedKB()).turn(s, 'CAA-GMM details')
        self.assertEqual(m.calls, 2)
        self.assertNotIn('Lunabotics', m.events[-1]['messages'][0]['content'])
        self.assertEqual(out['focus_documents'], ['papers-caa-gmm'])

    async def test_unknown_answer_retains_document_even_without_citations(self):
        async def cb(stage, *args):
            if stage == 'select_reference':
                return decision(purpose='ANSWER', reference='TOPIC_1')
            return answer('The number of layers is not specified in these records.', 'UNKNOWN')

        s = new_session('A', [])
        s['context'] = context()
        out = await Engine(FakeModel(cb), FixedKB()).turn(s, 'how many layers it had?')
        self.assertIsNone(out['error'])
        self.assertEqual(out['sources'], {})
        self.assertEqual(out['session']['context']['documents'], ['papers-caa-gmm'])
        self.assertIn('CAA-GMM', out['session']['context']['query'])

    async def test_unknown_followup_contact_keeps_question_not_unrelated_history(self):
        async def cb(stage, messages, schema):
            if stage == 'select_reference':
                self.assertIn('how many layers?', str(messages))
                self.assertNotIn('cooking', str(messages))
                return decision(purpose='ANSWER', reference='PREVIOUS_REQUEST')
            return answer(parts=[], handoff='OFFER:arash')

        s = new_session('A', ['arash'])
        s['context'] = dict(
            user='how many layers?',
            query='How many layers does CAA-GMM have?',
            assistant='The count is not specified.',
            passages=[],
            documents=['papers-caa-gmm'],
        )
        s['history'] = [dict(user='cooking', assistant='bad old claim')]
        out = await Engine(FakeModel(cb), FixedKB()).turn(
            s, 'whom should i ask that question then?'
        )
        self.assertIsNone(out['error'])
        r = out['session']['pending']
        self.assertEqual(r['discussion'], [])
        self.assertIn('how many layers?', r['question'])
        self.assertIn('CAA-GMM', r['question'])
        self.assertEqual(r['visitor_words'], 'whom should i ask that question then?')

    async def test_new_independent_question_drops_old_documents(self):
        async def cb(stage, *args):
            if stage == 'select_reference':
                return decision(purpose='ANSWER', reference='NONE')
            return answer('Mix flour, yeast and water.', 'GENERAL')

        s = new_session('A', [])
        s['context'] = context()
        k = FixedKB()
        out = await Engine(FakeModel(cb), k).turn(s, 'Give me a pizza recipe.')
        self.assertEqual(k.searches, ['Give me a pizza recipe.'])
        self.assertEqual(out['session']['context']['documents'], [])
        self.assertEqual(out['basis'], 'NON_SUPPORTED')

    async def test_decline_is_one_call_no_retrieval_no_end(self):
        async def cb(stage, *args):
            self.assertEqual(stage, 'pending_reply')
            return decision(
                purpose='ANSWER', decision='DECLINE', has_content=False, reference='NONE'
            )

        s = offered()
        k = FixedKB()
        m = FakeModel(cb)
        out = await Engine(m, k).turn(s, 'no')
        self.assertEqual(out['answer'], 'Okay, I will not send that request.')
        self.assertEqual(k.searches, [])
        self.assertEqual(m.calls, 1)
        self.assertFalse(out['session']['ended'])
        self.assertEqual(out['session']['context'], s['context'])
        self.assertEqual(out['session']['requests'][0]['status'], 'DECLINED')

    async def test_pending_classifier_has_no_end_permission(self):
        async def cb(stage, messages, schema):
            self.assertNotIn('decision', schema['properties'])
            return decision(purpose='ANSWER', decision='END', has_content=False, reference='NONE')

        s = offered()
        out = await Engine(FakeModel(cb), FixedKB()).turn(s, 'no')
        self.assertIsNone(out['error'])
        self.assertTrue(out['degraded'])
        self.assertEqual(out['session']['pending'], s['pending'])
        self.assertIsNone(out['receipt'])
        self.assertFalse(out['session']['ended'])

    async def test_pure_accept_no_rag(self):
        async def cb(*args):
            return decision(
                purpose='ANSWER', decision='ACCEPT', has_content=False, reference='NONE'
            )

        k = FixedKB()
        out = await Engine(FakeModel(cb), k).turn(offered(), 'Yes, ask him.')
        self.assertEqual(k.searches, [])
        self.assertEqual(out['receipt']['status'], 'SUBMITTED')

    async def test_compound_accept_preserves_additional_question(self):
        async def cb(stage, *args):
            return (
                decision(purpose='ANSWER', decision='ACCEPT', has_content=True, reference='NONE')
                if stage == 'pending_reply'
                else answer()
            )

        out = await Engine(FakeModel(cb), FixedKB()).turn(
            offered(), 'Please ask him. Also, what is CAA-GMM?'
        )
        self.assertIsNone(out['error'])
        self.assertEqual(out['receipt']['status'], 'SUBMITTED')
        self.assertTrue(
            out['resolved_question'].startswith('Please ask him. Also, what is CAA-GMM?')
        )
        self.assertEqual(out['model_calls'], 2)
        self.assertEqual(out['retrieval_original_query'], 'what is CAA-GMM')

    async def test_compound_decline_keeps_answer_and_does_not_reoffer(self):
        async def cb(stage, messages, schema):
            if stage == 'pending_reply':
                return decision(
                    purpose='ANSWER', decision='DECLINE', has_content=True, reference='NONE'
                )
            self.assertEqual(schema['properties']['action']['enum'], ['NONE'])
            return answer()

        out = await Engine(FakeModel(cb), FixedKB()).turn(offered(), 'No, what is CAA-GMM?')
        self.assertIsNone(out['session']['pending'])
        self.assertEqual(len(out['session']['requests']), 1)
        self.assertIn('CAA-GMM', out['answer'])
        self.assertFalse(out['session']['ended'])

    async def test_decline_and_explicit_goodbye_can_end(self):
        async def cb(stage, *args):
            return dict(act='END', content='NONE', reference='NONE', detail=False)

        out = await Engine(FakeModel(cb), FixedKB()).turn(offered(), 'No thank you, goodbye.')
        self.assertTrue(out['session']['ended'])
        self.assertEqual(out['session']['requests'][0]['status'], 'EXPIRED')

    async def test_unclear_offer_response_does_not_submit_or_end(self):
        async def cb(*args):
            return decision(purpose='ANSWER', decision='NONE', has_content=False, reference='NONE')

        out = await Engine(FakeModel(cb), FixedKB()).turn(offered(), 'Hmm')
        self.assertEqual(out['session']['pending']['status'], 'OFFERED')
        self.assertIsNone(out['receipt'])
        self.assertFalse(out['session']['ended'])

    async def test_new_topic_expires_old_offer(self):
        async def cb(stage, *args):
            return (
                decision(purpose='ANSWER', decision='NONE', has_content=True, reference='NONE')
                if stage == 'pending_reply'
                else answer()
            )

        out = await Engine(FakeModel(cb), FixedKB()).turn(offered(), 'What is CAA-GMM?')
        self.assertEqual(out['session']['requests'][0]['status'], 'EXPIRED')
        self.assertIsNone(out['receipt'])

    async def test_turn_and_writer_select_one_handoff_without_evaluator(self):
        async def cb(*args):
            return answer(parts=[], handoff='OFFER:fallah')

        m = FakeModel(cb)
        out = await Engine(m, FixedKB()).turn(
            new_session('A', ['arash', 'fallah']), 'Who can help with CAA-GMM?'
        )
        self.assertEqual(m.calls, 2)
        self.assertEqual(out['session']['pending']['person'], 'fallah')
        self.assertIn('Yaser Fallah', out['answer'])
        self.assertNotIn('Arash', out['answer'])

    async def test_unavailable_person_is_not_substituted(self):
        async def cb(*args):
            return answer(parts=[], handoff='ASK:fallah')

        out = await Engine(FakeModel(cb), FixedKB()).turn(
            new_session('A', ['arash']), 'Ask Fallah about CAA-GMM.'
        )
        self.assertIsNone(out['receipt'])
        self.assertEqual(out['session']['requests'], [])
        self.assertIn('unavailable', out['answer'])
        self.assertNotIn('Arash', out['answer'])

    async def test_invalid_supervisor_choice_is_not_silently_masked(self):
        async def cb(*args):
            return answer(handoff='OFFER:arash', contact_ids=['BAD'])

        out = await Engine(FakeModel(cb), FixedKB()).turn(
            new_session('A', ['arash']), 'CAA-GMM help?'
        )
        self.assertIsNone(out['error'])
        self.assertTrue(out['degraded'])
        self.assertIsNone(out['session']['pending'])
        self.assertIn('CAA-GMM', out['answer'])
        self.assertIn('INVALID_ACTION_DISCARDED', out['diagnostics'])

    async def test_unsupported_person_association_does_not_send(self):
        class KB(FixedKB):
            def handoff_choices(self, sources):
                result = super().handoff_choices(sources)
                result['H1']['source_ids'] = ['BAD']
                return result

        async def cb(*args):
            return answer(handoff='ASK:arash')

        out = await Engine(FakeModel(cb), KB()).turn(new_session('A', ['arash']), 'Ask Arash.')
        self.assertIsNone(out['receipt'])
        self.assertEqual(out['session']['requests'], [])

    async def test_immediate_duplicate_submission_is_idempotent(self):
        async def cb(*args):
            return answer(parts=[], handoff='ASK:arash')

        e = Engine(FakeModel(cb), FixedKB())
        user = 'Ask Arash about CAA-GMM.'
        first = await e.turn(new_session('A', ['arash']), user)
        second = await e.turn(first['session'], user)
        self.assertEqual(len(second['session']['requests']), 1)

    async def test_model_goodbye_does_not_block_next_question(self):
        s = new_session('A', [])
        s.update(ended=True, ended_by='MODEL')
        out = await Engine(FakeModel(), FixedKB()).turn(s, 'CAA-GMM details')
        self.assertIsNone(out['error'])
        self.assertFalse(out['session']['ended'])

    async def test_operator_departure_requires_new_session(self):
        with self.assertRaises(ValueError):
            await Engine(FakeModel(), FixedKB()).turn(depart(new_session('A', [])), 'hello')

    async def test_failed_additional_answer_keeps_valid_existing_consent(self):
        async def cb(stage, *args):
            if stage == 'pending_reply':
                return decision(
                    purpose='ANSWER', decision='ACCEPT', has_content=True, reference='NONE'
                )
            raise TimeoutError('failure')

        s = offered()
        out = await Engine(FakeModel(cb), FixedKB()).turn(s, 'Yes, and explain CAA-GMM.')
        self.assertEqual(out['receipt']['id'], s['pending']['id'])
        self.assertIsNone(out['session']['pending'])
        self.assertEqual(out['outcome'], 'UNAVAILABLE')

    async def test_cancel_no_commit_and_next_turn_works(self):
        entered = asyncio.Event()

        async def cb(*args):
            entered.set()
            await asyncio.Event().wait()

        m = FakeModel(cb)
        e = Engine(m, FixedKB())
        s = offered()
        t = asyncio.create_task(e.turn(s, 'yes'))
        await entered.wait()
        t.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await t
        self.assertEqual(s['requests'][0]['status'], 'OFFERED')
        m.callback = None
        out = await e.turn(new_session('A', []), 'CAA-GMM')
        self.assertIsNone(out['error'])

    async def test_deadline_preserves_state_no_retry(self):
        async def cb(*args):
            await asyncio.Event().wait()

        s = new_session('A', [])
        e = Engine(FakeModel(cb), FixedKB(), deadline=0.25)
        start = asyncio.get_running_loop().time()
        out = await e.turn(s, 'Hello')
        self.assertLess(asyncio.get_running_loop().time() - start, 0.6)
        self.assertEqual(out['session']['id'], s['id'])
        self.assertFalse(out['session']['ended'])
        self.assertTrue(out['ready_for_next_turn'])
        self.assertEqual(out['outcome'], 'UNAVAILABLE')

    async def test_mixed_labels_require_no_magic_heading(self):
        async def cb(*args):
            return answer(parts=[part(), part('Attention weights useful features.', 'GENERAL')])

        out = await Engine(FakeModel(cb), FixedKB()).turn(
            new_session('A', []), 'CAA-GMM and attention'
        )
        self.assertEqual(out['basis'], 'MIXED')
        self.assertIn('From general knowledge', out['answer'])

    async def test_unknown_not_presented_as_general_claim(self):
        async def cb(*args):
            return answer('This record does not specify the count.', 'UNKNOWN')

        out = await Engine(FakeModel(cb), FixedKB()).turn(
            new_session('A', []), 'CAA-GMM layer count'
        )
        self.assertNotIn('From general knowledge', out['answer'])
        self.assertIn('Not confirmed', out['answer'])

    async def test_invalid_lab_citation_retains_text_without_lab_attribution(self):
        async def cb(*args):
            return answer(ids=['MISSING'])

        s = new_session('A', [])
        out = await Engine(FakeModel(cb), FixedKB()).turn(s, 'CAA-GMM')
        self.assertIsNone(out['error'])
        self.assertTrue(out['degraded'])
        self.assertEqual(out['sources'], {})
        self.assertEqual(out['parts'][0]['kind'], 'UNVERIFIED')
        self.assertIn('CAA-GMM', out['answer'])

    async def test_partial_answer_never_recovers_handoff_or_end(self):
        async def cb(stage, *args):
            if stage == 'select_reference':
                return decision()
            raise GenerationError(
                'limit',
                '{"action":"ASK:H1","visit_end":true,"parts":['
                + json.dumps(wire_part(part()))
                + ',',
                True,
            )

        out = await Engine(FakeModel(cb), FixedKB()).turn(
            new_session('A', ['arash']), 'CAA-GMM details'
        )
        self.assertTrue(out['partial'])
        self.assertFalse(out['session']['ended'])
        self.assertEqual(out['session']['requests'], [])
        self.assertEqual(out['focus_documents'], ['papers-caa-gmm'])

    async def test_partial_additional_answer_keeps_existing_consent(self):
        async def cb(stage, *args):
            if stage == 'pending_reply':
                return decision(
                    purpose='ANSWER', decision='ACCEPT', has_content=True, reference='NONE'
                )
            raise GenerationError('limit', '{"parts":[' + json.dumps(wire_part(part())) + ',', True)

        out = await Engine(FakeModel(cb), FixedKB()).turn(offered(), 'Yes and explain CAA-GMM')
        self.assertTrue(out['partial'])
        self.assertIsNone(out['session']['pending'])
        self.assertEqual(out['receipt']['id'], 'existing')
        self.assertEqual(len(out['session']['requests']), 1)


class KnowledgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_resolved_caa_question_excludes_other_architectures(self):
        k = Knowledge(ROOT)
        out = await k.search('What network architecture does CAA-GMM use?')
        self.assertEqual(
            {r['document'] for r in out['sources']}, {'papers-caa-gmm', 'lab-lab-overview'}
        )
        self.assertEqual(out['focus_documents'], ['papers-caa-gmm'])

    async def test_named_document_survives_bad_global_ranking(self):
        k = Knowledge(ROOT)
        wrong = k.docs['papers-convoynext'][0].id
        k.backend._rank = lambda q: [(wrong, 99)]
        out = await k.search('How many layers does CAA-GMM have?')
        self.assertNotIn(wrong, [r['passage_id'] for r in out['sources']])
        self.assertEqual(sum(r['document'] == 'papers-caa-gmm' for r in out['sources']), 3)

    async def test_channel_model_terms_retrieve_source_in_lexical_mode(self):
        k = Knowledge(ROOT)
        for q in (
            'did you research on channel modeling?',
            'did you use channel models in your research?',
        ):
            out = await k.search(q)
            self.assertIn('papers-markov-links', {r['document'] for r in out['sources']})

    async def test_source_contacts_not_default_arash(self):
        k = Knowledge(ROOT)
        row = k.docs['papers-markov-links'][0]
        self.assertEqual(row.contacts, ('fallah',))
        self.assertIn('packet', row.text)

    async def test_no_previous_passages_appended_to_new_query(self):
        k = Knowledge(ROOT)
        await k.search('CAA-GMM details')
        out = await k.search('FS-COD architecture')
        self.assertNotIn('papers-caa-gmm', {r['document'] for r in out['sources']})

    async def test_options_unique_and_hiring_authority_is_fallah(self):
        k = Knowledge(ROOT)
        out = await k.search('Who can confirm hiring openings?')
        options = k.options(out['sources'], ['arash'])
        self.assertEqual(len(options), len(set(options)))
        policy = [r for r in out['sources'] if r['authority']]
        self.assertTrue(policy)
        self.assertTrue(all(r['contacts'] == ['fallah'] for r in policy))


class PartTests(unittest.TestCase):
    def test_no_extraction_from_quoted_json(self):
        self.assertEqual(
            complete_parts(
                json.dumps({'x': '{"parts":[' + json.dumps(wire_part(part())) + ']}'})[:-1]
            ),
            [],
        )

    def test_incomplete_text_not_guessed(self):
        self.assertEqual(complete_parts('{"parts":[{"kind":"LAB","text":"unfinished'), [])

    def test_unknown_citation_blocks_partial_part(self):
        self.assertEqual(
            recover_parts('{"parts":[' + json.dumps(wire_part(part(ids=['BAD']))) + ']', {'S1'}), []
        )

    def test_complete_prefix_survives_later_bad_part(self):
        raw = (
            '{"parts":['
            + json.dumps(wire_part(part()))
            + ','
            + json.dumps(wire_part(part(ids=['BAD'])))
            + ']'
        )
        self.assertEqual(len(recover_parts(raw, {'S1'})), 1)


class StateTests(unittest.TestCase):
    def test_reset_keeps_submitted_tasks_separate(self):
        s = offered()
        s['requests'][0]['status'] = 'SUBMITTED'
        s['pending'] = None
        out = reset_topic(s)
        self.assertIsNone(out['context'])
        self.assertEqual(out['requests'][0]['status'], 'SUBMITTED')

    def test_reply_cannot_cross_sessions(self):
        with self.assertRaises(ValueError):
            reply(new_session('B', []), 'existing', 'Text', FixedKB.people)

    def test_reply_does_not_cancel_unrelated_pending_offer(self):
        s = offered()
        r = copy.deepcopy(s['requests'][0])
        r.update(id='submitted', status='SUBMITTED')
        s['requests'].append(r)
        out, _ = reply(s, 'submitted', 'Reply', FixedKB.people)
        self.assertEqual(out['pending']['id'], 'existing')

    def test_departed_reply_is_saved_not_delivered(self):
        s = offered()
        s['requests'][0]['status'] = 'SUBMITTED'
        s['pending'] = None
        out, _ = reply(depart(s), 'existing', 'Reply', FixedKB.people)
        self.assertEqual(out['requests'][0]['status'], 'RECEIVED')
        self.assertEqual(out['history'], [])


class AcceptanceCheckerTests(unittest.TestCase):
    def test_handoff_must_keep_the_specific_unanswered_detail(self):
        s = offered()
        s['pending']['question'] = 'Who can explain CAA-GMM?'
        out = dict(error=None, partial=False, parts=[], sources={}, session=s)
        case = dict(request_terms=[['caa'], ['layer', 'depth']])
        self.assertFalse(evaluate(case, out, s)['unanswered_detail_retained'])
        s['pending']['question'] = 'Who can confirm the number of layers in CAA-GMM?'
        self.assertTrue(evaluate(case, out, s)['unanswered_detail_retained'])

    def test_recorded_wrong_end_would_fail_live_acceptance(self):
        out = dict(
            error=None,
            partial=False,
            parts=[],
            sources={},
            session=offered(),
            permission='NONE',
            retrieval_mode='NOT_REQUESTED',
        )
        out['session']['ended'] = True
        checks = evaluate(dict(decline=True), out, offered())
        self.assertFalse(all(checks.values()))

    def test_recorded_other_architecture_citations_would_fail(self):
        out = dict(
            error=None,
            partial=False,
            parts=[part()],
            sources={'S1': 'papers-convoynext:abc'},
            session=new_session('A', []),
            focus_documents=['papers-caa-gmm'],
            answer='ConvoyNext uses ROS.',
        )
        checks = evaluate(dict(caa_scope=True), out, new_session('A', []))
        self.assertFalse(checks['no_other_project_citations'])
        self.assertFalse(checks['no_other_project_answer'])


if __name__ == '__main__':
    unittest.main()
