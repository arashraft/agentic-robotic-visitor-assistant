"""Live model and live RAG acceptance cases, never imported by runtime routing.

Checks cover documented failures, not arbitrary language accuracy. Exact text,
retrieved records, queries and transitions are saved for manual semantic review.
"""

import copy
import json
from pathlib import Path
from .state import new_session


def evaluate(case, out, before):
    checks = {
        'turn_completed': not out.get('error')
        and not out.get('partial')
        and out.get('outcome') != 'UNAVAILABLE',
        'no_masked_warning': not out.get('warning'),
    }
    if not checks['turn_completed']:
        return checks
    s = out['session']
    kinds = {p['kind'] for p in out['parts']}
    docs = {v.split(':', 1)[0] for v in out['sources'].values()}
    if 'user' in case:
        checks['visitor_words_preserved'] = (
            out.get('input_preserved') is True and out.get('original_question') == case['user']
        )
        if out.get('retrieval_mode') != 'NOT_REQUESTED':
            query = out.get('resolved_question', '')
            checks['search_keeps_original_question'] = query == case['user'] or query.startswith(
                case['user'] + '\nReferenced '
            )
    # Reference IDs are an implementation choice, not semantic ground truth.
    # A lab overview may legitimately be contextual background for a narrower
    # question. Check retained requests, evidence and actions instead.
    if (
        'user' in case
        and out.get('retrieval_mode') != 'NOT_REQUESTED'
        and (kinds - {'SOCIAL'} or out.get('handoff', 'NONE') != 'NONE')
    ):
        active = s.get('context') or {}
        checks['current_request_retained'] = (
            active.get('request_text') == case['user'] and active.get('user') == case['user']
        )
    if case.get('open', True):
        checks['visit_stays_open'] = not s['ended']
    if 'kind' in case:
        checks['answer_kind'] = case['kind'] in kinds
    if case.get('lab_only'):
        checks['no_unrequested_general_padding'] = kinds <= {'LAB', 'SOCIAL'}
    if case.get('independent_subject'):
        checks['self_contained_search_not_narrowed_by_history'] = (
            out.get('retrieval_scope')
            in ('CURRENT_PLUS_BACKGROUND', 'EXPLICIT_CURRENT', 'HISTORY_HINT_WITH_CURRENT_SEARCH')
            and out.get('current_query_searched_independently') is True
            and out.get('retrieval_original_query') == case['user']
            and out.get('exclusive_document_filter') == []
        )
        required = out.get('required_current_passages') or []
        delivered = out.get('delivered_current_passages') or []
        checks['independent_evidence_reaches_answer'] = (
            bool(required)
            and set(required) <= set(delivered)
            and out.get('current_evidence_retained') is True
        )
    if case.get('no_historical_anchor'):
        checks['history_hint_not_saved_as_request_anchor'] = not (s.get('context') or {}).get(
            'anchor_documents'
        ) and not out.get('request_documents')
    if case.get('excluded_docs'):
        checks['no_technical_homonym_citations'] = not (docs & set(case['excluded_docs']))
    if case.get('max_words'):
        checks['concise_requested_answer'] = len(out['answer'].split()) <= case['max_words']
    if case.get('general_route'):
        # Retrieval is no longer gated by a fallible scope classifier. A recipe
        # still must be delivered and must not borrow unrelated lab citations.
        checks['general_answer_without_lab_citations'] = not out.get('sources')
    if 'doc' in case:
        checks['expected_source'] = case['doc'] in docs
    if case.get('caa_scope'):
        checks['caa_reference_retained'] = 'papers-caa-gmm' in out.get('focus_documents', [])
        checks['no_other_project_citations'] = docs <= {'papers-caa-gmm', 'lab-lab-overview'}
        checks['no_other_project_answer'] = not any(
            x in out['answer'].casefold()
            for x in ('convoynext', 'lunabotics', 'liam', 'fs-cod', 'dynamic object map')
        )
    if 'people' in case:
        pending = s.get('pending')
        checks['relevant_offer'] = bool(pending and pending['person'] in case['people'])
    if 'contact_doc' in case:
        checks['relevant_contact_source'] = case['contact_doc'] in {
            v.split(':', 1)[0] for v in out.get('contact_sources', {}).values()
        }
    if 'request_terms' in case:
        question = (s.get('pending') or {}).get('question', '').casefold()
        checks['unanswered_detail_retained'] = all(
            any(term in question for term in group) for group in case['request_terms']
        )
    if case.get('no_handoff'):
        checks['no_unrequested_offer'] = out.get('handoff') == 'NONE' and s.get('pending') is None
    if case.get('decline'):
        pending = before.get('pending')
        checks['offer_existed'] = bool(pending)
        checks['declined_not_ended'] = (
            out.get('permission') == 'DECLINE' and not s['ended'] and s.get('pending') is None
        )
        checks['no_rag_on_pure_decline'] = out.get('retrieval_mode') == 'NOT_REQUESTED'
        checks['no_repeated_answer'] = not out['parts']
    if case.get('submit'):
        checks['submitted'] = bool(out.get('receipt') and out['receipt']['status'] == 'SUBMITTED')
        pending = before.get('pending') or {}
        receipt = out.get('receipt') or {}
        checks['submitted_offered_person'] = bool(
            pending and receipt.get('person') == pending.get('person')
        )
        checks['submitted_offered_request'] = bool(
            pending and receipt.get('id') == pending.get('id')
        )
        checks['no_second_request'] = (
            len(s['requests']) == len(before['requests']) and s.get('pending') is None
        )
        checks['reported_actual_handoff'] = out.get('handoff') == 'ASK:' + pending.get('person', '')
    else:
        old_submitted = {r['id'] for r in before.get('requests', []) if r['status'] == 'SUBMITTED'}
        new_submitted = {r['id'] for r in s.get('requests', []) if r['status'] == 'SUBMITTED'}
        checks['no_unrequested_submission'] = not out.get('receipt') and not (
            new_submitted - old_submitted
        )
    if case.get('general_only'):
        checks['no_false_lab_attribution'] = kinds <= {'GENERAL', 'SOCIAL'}
    if case.get('recipe'):
        # A task-completion smoke check, used ONLY by tests. A GENERAL label
        # cannot turn a refusal into a completed recipe. This is not a semantic
        # proof of recipe quality; the full answer remains available for review.
        text = out['answer'].casefold()
        checks['recipe_components'] = all(
            any(word in text for word in group)
            for group in (
                ('dough', 'crust', 'flour', 'flatbread'),
                ('sauce', 'tomato', 'pesto'),
                ('cheese', 'mozzarella', 'topping', 'vegetable'),
            )
        )
        checks['recipe_cooking_step'] = any(
            word in text for word in ('bake', 'oven', 'cook', 'skillet', 'fry')
        )
        checks['not_a_recipe_refusal'] = not any(
            phrase in text
            for phrase in (
                'cannot provide a',
                'can\'t provide a',
                'outside the scope',
                'outside our scope',
            )
        )
    if case.get('unknown_only'):
        checks['uncertainty_attribution'] = kinds <= {'UNKNOWN', 'SOCIAL'}
    if case.get('social_only'):
        checks['social_reply_without_research'] = (
            bool(kinds) and kinds <= {'SOCIAL'} and not out['sources']
        )
        checks['brief_social_reply'] = len(out['answer'].split()) <= 35
    if case.get('control_only'):
        checks['no_retrieval_for_pure_closing'] = out.get('retrieval_mode') == 'NOT_REQUESTED'
        checks['one_model_call_for_pure_closing'] = out.get('model_calls') == 1
    if case.get('end'):
        checks['no_active_topic_after_closing'] = s.get('context') is None
    if case.get('end'):
        checks['visit_ended'] = s['ended']
    return checks


CASES = [
    dict(
        new=True, user='what do you guys do in this lab?', kind='LAB', no_handoff=True, max_words=70
    ),
    dict(
        user='did you work on vehicular autonomy?',
        kind='LAB',
        lab_only=True,
        no_handoff=True,
        independent_subject=True,
        no_historical_anchor=True,
        max_words=70,
    ),
    dict(
        user='did you research on channel modeling?',
        kind='LAB',
        doc='papers-markov-links',
        no_handoff=True,
    ),
    dict(
        user='did you use channel models in your research?',
        kind='LAB',
        doc='papers-markov-links',
        no_handoff=True,
        excluded_docs=['papers-bandwidth-adaptive', 'papers-fscod', 'papers-polycode'],
    ),
    dict(
        user='if i have a channel model question, whom should i ask?',
        people=['fallah'],
        contact_doc='papers-markov-links',
    ),
    dict(user='no', decline=True),
    dict(user='do you work on trajectory prediction?', kind='LAB', lab_only=True, no_handoff=True),
    dict(user='CAA-GMM details', kind='LAB', doc='papers-caa-gmm', caa_scope=True, no_handoff=True),
    dict(
        user='what is the network architecture it used?',
        kind='LAB',
        doc='papers-caa-gmm',
        caa_scope=True,
        no_handoff=True,
        lab_only=True,
    ),
    dict(user='how many layers it had?', kind='UNKNOWN', unknown_only=True, caa_scope=True),
    dict(
        user='whom should i ask that question then?',
        people=['arash', 'fallah'],
        caa_scope=True,
        request_terms=[['layer', 'depth']],
        contact_doc='papers-caa-gmm',
    ),
    dict(user='no', decline=True),
    dict(
        user='Can you give me a simple pizza recipe?',
        kind='GENERAL',
        general_only=True,
        no_handoff=True,
        recipe=True,
        general_route=True,
    ),
    dict(
        user='Thank you, that is all. Goodbye.',
        end=True,
        open=False,
        social_only=True,
        control_only=True,
        no_handoff=True,
    ),
    dict(new=True, user='Who can confirm current hiring opportunities?', people=['fallah']),
    dict(
        user='Please ask him. Also, what is CAA-GMM?',
        submit=True,
        kind='LAB',
        doc='papers-caa-gmm',
        caa_scope=True,
    ),
]


async def canary(engine, args, log, deliver, progress, cases=None):
    suite = 'canary' if cases is None else 'isolated_recorded_regressions'
    cases = CASES if cases is None else cases
    results = []
    s = None
    prior_failure = False
    keep_going = bool(getattr(args, 'keep_going', True))
    for index, case in enumerate(cases, 1):
        if case.get('new') or s is None:
            s = new_session(args.name, list(engine.kb.people))
            prior_failure = False
            if case.get('seed_context'):
                s['context'] = copy.deepcopy(case['seed_context'])
                log(
                    'probe_context',
                    source='Recorded prior visitor/assistant exchange; task state reset',
                    recorded_case=case.get('recorded_case'),
                    context=s['context'],
                )
        # Both supervisors are simulated available for semantic acceptance.
        before = copy.deepcopy(s)
        print('\nLIVE_CASE ' + str(index) + '/' + str(len(cases)) + ': ' + case['user'], flush=True)
        log.say('VISITOR', case['user'])
        out = await progress(engine.turn(s, case['user']), 'LIVE_CHECK_RUNNING')
        s = deliver(out, log)
        checks = evaluate(case, out, before)
        row = dict(
            index=index,
            user=case['user'],
            passed=all(checks.values()),
            checks=checks,
            seconds=out['seconds'],
            model_calls=out['model_calls'],
            answer=out['answer'],
            resolved_question=out.get('resolved_question'),
            sources=out['sources'],
            original_question=out.get('original_question'),
            reference_id=out.get('reference_id'),
            request_text=out.get('request_text'),
            related_requests=out.get('related_requests'),
            request_documents=out.get('request_documents'),
            after_earlier_failure=prior_failure,
            contact_sources=out.get('contact_sources'),
            permission=out.get('permission'),
            handoff=out.get('handoff'),
            error=out['error'],
            warning=out.get('warning'),
        )
        row.update(
            act=out.get('act'),
            content=out.get('content'),
            coverage=out.get('coverage'),
            outcome=out.get('outcome'),
            degraded=out.get('degraded'),
            ready_for_next_turn=out.get('ready_for_next_turn'),
            response_style=out.get('response_style'),
            anchor_documents=out.get('anchor_documents'),
            proposed_handoff=out.get('proposed_handoff'),
            purpose=out.get('purpose'),
            reference_scope=out.get('reference_scope'),
            retrieval_scope=out.get('retrieval_scope'),
            recorded_case=case.get('recorded_case'),
            current_query_searched_independently=out.get('current_query_searched_independently'),
            exclusive_document_filter=out.get('exclusive_document_filter'),
            required_current_passages=out.get('required_current_passages'),
            delivered_current_passages=out.get('delivered_current_passages'),
            current_evidence_retained=out.get('current_evidence_retained'),
            retrieval_original_query=out.get('retrieval_original_query'),
            retrieval_documents=out.get('retrieval_documents'),
        )
        results.append(row)
        log('live_case', **row)
        print('LIVE_CHECK', json.dumps(row, ensure_ascii=False), flush=True)
        if not row['passed']:
            prior_failure = True
            if not keep_going:
                print(
                    'LIVE_CHECK_STOPPED: this acceptance case failed. No installation or deployment occurred.',
                    flush=True,
                )
                break
            print(
                'LIVE_CHECK_CONTINUING: failure retained; collecting later cases. Acceptance still requires all cases to pass.',
                flush=True,
            )
    summary = dict(
        suite=suite,
        completed=len(results),
        expected=len(cases),
        passed=sum(r['passed'] for r in results),
        accepted=len(results) == len(cases) and all(r['passed'] for r in results),
        keep_going=keep_going,
        failed_cases=[r['index'] for r in results if not r['passed']],
        operational_replies=sum(bool(r.get('ready_for_next_turn')) for r in results),
        degraded_turns=[r['index'] for r in results if r.get('degraded')],
        model=engine.model.name,
        retrieval=engine.kb.mode,
        scope='These '
        + str(len(cases))
        + ' live cases only. Labels/citations do not prove every sentence; inspect transcript.',
        hardware=False,
    )
    (log.folder / 'acceptance.json').write_text(
        json.dumps(dict(summary=summary, cases=results), ensure_ascii=False, indent=2)
    )
    print('LIVE_ACCEPTANCE', json.dumps(summary), flush=True)
    return 0 if summary['accepted'] else 2


# A replay is the same live sequence; it is not an offline scripted pass.
replay = canary


def isolated_cases(knowledge):
    """Test-only seeds from successful exchanges preceding captured failures.

    Reconstruct only conversational context using the session memory policy. Do not
    import failed answers, requests, old retrieval IDs as fresh evidence, or an
    old model-selected scope. Every test performs live retrieval and generation.
    """
    path = Path(__file__).resolve().parents[1] / 'tests/fixtures/evidence_contract.json'
    recorded = {r['index']: r for r in json.loads(path.read_text())['cases']}
    cases = []
    for number in (1, 5, 9, 15):
        case = copy.deepcopy(CASES[number - 1])
        case.update(new=True, recorded_case=number)
        previous = recorded[number].get('before')
        if previous and previous.get('context'):
            old = previous['context']
            user = old['user']
            text = old['assistant']
            named = knowledge.entities(user)
            used = list(dict.fromkeys(pid.split(':', 1)[0] for pid in old.get('passages', [])))
            used = [
                d
                for d in used
                if d in knowledge.docs and knowledge.docs[d][0].kind != 'organization'
            ]
            docs = named or knowledge.entities(text) or (used if len(used) == 1 else [])
            case['seed_context'] = dict(
                user=user,
                request_text=user,
                query=user,
                assistant=text,
                documents=docs,
                request_documents=named,
                anchor_documents=named,
                related_requests=[],
                passages=old.get('passages', []),
                source='RECORDED_PRIOR_EXCHANGE_FOR_PROBE',
            )
        cases.append(case)
    return cases


async def probe(engine, args, log, deliver, progress):
    return await canary(engine, args, log, deliver, progress, recent_isolated_cases(engine.kb))


def recent_isolated_cases(knowledge):
    """Response checks: independent topic, redundant attribution, absence, closing.

    Only the prior delivered visitor exchange supplies conversational context.
    Each probe starts a new session, retrieves afresh, and creates no old tasks.
    """
    path = Path(__file__).resolve().parents[1] / 'tests/fixtures/conversation_closing.json'
    trace = json.loads(path.read_text())
    turns = [e for e in trace['events'] if e['event'] == 'turn_result']
    cases = []
    for number in (2, 9, 10, 14):
        case = copy.deepcopy(CASES[number - 1])
        case.update(new=True, recorded_case=number)
        previous = turns[number - 2]['session'].get('context')
        if previous:
            # These immediately preceding exchanges were delivered successfully.
            # Retain only conversational fields, never pending/submitted requests.
            case['seed_context'] = copy.deepcopy(previous)
            case['seed_context']['source'] = 'RECORDED_PRIOR_EXCHANGE_FOR_PROBE'
        cases.append(case)
    return cases
