"""Resolve references before retrieval; compose answer and handoff together.

No source mutations or real messages. CLI delivery precedes accepting state.
"""

import asyncio
import copy
import json
import time
import uuid
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from .prompts import (
    REFERENCE,
    ANSWER,
    CONTACT,
    reference_schema,
    answer_schema,
    contact_schema,
    with_schema,
)
from . import context, consultation, controls
from .parts import decode_part, render, usable_parts, recover_usable_parts
from .model import GenerationError


class Turn(TypedDict, total=False):
    """Transient graph state for one utterance, separate from the persistent session.

    user is the verbatim input; query is the retrieval text; evidence holds source
    passages; permission controls a specific offer; result is a proposed turn.
    The caller must confirm delivery before accepting the proposed session.
    """

    user: str
    session: dict
    until: float
    permission: str
    query: str
    resolution_source: str
    reference_id: str
    reference: dict
    reference_scope: str
    purpose: str
    act: str
    content: str
    detail: bool
    unbound_accept: bool
    coverage: str
    request_text: str
    related_requests: list
    referenced_documents: list
    input_preserved: bool
    evidence: dict
    options: dict
    handoffs: dict
    answer: dict
    partial: bool
    warning: str
    result: dict
    decision_valid: bool
    diagnostics: list
    degraded: bool
    unavailable: bool
    consultation_questions: dict
    recover_unbound: bool
    declined_followup: bool
    contact_issue: str
    handoff_topic: str
    handoff_topic_valid: bool
    bound_consultation: dict
    recipient: str
    duplicate_request_id: str
    consultation_prepared: bool
    handoff_text: str
    additional_question: str
    control_source: str
    availability_query: bool


class Engine:
    """Run a bounded text turn through reference, evidence and consultation stages.

    The graph proposes dialogue state. Audio/robot controllers own delivery and
    commit. A model-generated contact choice cannot grant visitor permission.
    """

    def __init__(self, model, knowledge, log=None, deadline=12):
        self.model = model
        self.kb = knowledge
        self.log = log or (lambda *a, **k: None)
        self.deadline = deadline
        self.lock = asyncio.Lock()
        g = StateGraph(Turn)
        for name in ('resolve', 'read', 'answer', 'contact', 'extra_answer', 'finalize'):

            async def node(state, stage=name):
                self._latest = dict(state)
                update = await getattr(self, stage)(state)
                self._latest.update(update)
                return update

            g.add_node(name, node)
        g.add_edge(START, 'resolve')
        g.add_conditional_edges(
            'resolve',
            lambda s: 'content' if s['query'] else 'control',
            {'content': 'read', 'control': 'finalize'},
        )
        g.add_conditional_edges(
            'read',
            lambda s: (
                'contact'
                if s['purpose'] == 'CONTACT'
                and (
                    s.get('recover_unbound')
                    or s['permission']
                    not in ('ACCEPT', 'DECLINE', 'DISCUSS', 'UNCLEAR', 'UNBOUND_ACCEPT')
                )
                else 'answer'
            ),
            {'contact': 'contact', 'answer': 'answer'},
        )
        g.add_conditional_edges(
            'contact',
            lambda s: (
                'extra_answer' if s['content'] in ('CONTENT', 'CONTENT_AND_CONTACT') else 'finalize'
            ),
            {'extra_answer': 'extra_answer', 'finalize': 'finalize'},
        )
        g.add_edge('extra_answer', 'finalize')
        g.add_edge('answer', 'finalize')
        g.add_edge('finalize', END)
        self.graph = g.compile()

    def budget(self, state, maximum):
        """Return the remaining stage allowance, reserving time to finalize the turn."""
        left = state['until'] - time.monotonic() - 0.35
        if left < 0.1:
            raise TimeoutError('Turn deadline reached')
        return min(left, maximum)

    async def resolve(self, state):
        """Interpret the utterance and bind references to existing, source-owned context."""
        s = state['session']
        pending = s.get('pending')
        user = state['user']
        # A named new subject cannot bypass consent/reference resolution for
        # another clause. First turns also need semantic contact/general routing.
        refs = context.choices(s, self.kb)
        if controls.availability_question(user):
            names = [self.kb.people[p]['name'] for p in s['available'] if p in self.kb.people]
            text = (
                'Available in this session: ' + ', '.join(names) + '.'
                if names
                else 'No supervisor is marked available in this session.'
            )
            self.log('session_availability', available=s['available'])
            return dict(
                query='',
                act='RESPOND',
                content='NONE',
                purpose='SOCIAL',
                permission='NOT_APPLICABLE',
                decision_valid=True,
                availability_query=True,
                resolution_source='SESSION_STATE',
                control_source='SESSION_STATE',
                answer=dict(
                    parts=[dict(kind='SOCIAL', text=text, sources=[])],
                    handoff='NONE',
                    contact_sources=[],
                    end_visit=False,
                ),
            )
        schema = reference_schema(refs, bool(pending), self.kb.people)
        previous = s.get('context') or {}
        payload = dict(
            reference_choices={
                k: dict(kind=v['kind'], subjects=v.get('titles', [])) for k, v in refs.items()
            },
            known_people={k: v['name'] for k, v in self.kb.people.items()},
            active_visitor_question=previous.get('request_text', previous.get('user', '')),
            earlier_visitor_questions=previous.get('related_requests', [])[:2],
            previous_displayed_answer=previous.get('assistant', '')[:220],
        )
        if pending:
            payload['pending_offer'] = {
                k: pending[k] for k in ('person', 'name', 'question', 'offer_text')
            }
        messages = [
            dict(
                role='system',
                content=with_schema(REFERENCE, schema)
                + '\nCONVERSATION STATE:\n'
                + json.dumps(payload, ensure_ascii=False),
            ),
            dict(role='user', content=user),
        ]
        stage = 'pending_reply' if pending else 'select_reference'
        valid = True
        issues = []
        try:
            out = await self.model.generate(messages, schema, self.budget(state, 4), 100, stage)
            if not isinstance(out, dict):
                raise ValueError('Turn decision is not an object')
            # Accept old scope labels as CONTENT for recorded failure replays.
            # No value of content can suppress evidence for a content turn.
            old = {
                'LAB': 'CONTENT',
                'GENERAL': 'CONTENT',
                'MIXED': 'CONTENT',
                'LAB_AND_CONTACT': 'CONTENT_AND_CONTACT',
            }
            out = dict(out, content=old.get(out.get('content'), out.get('content')))
            if out.get('act') not in schema['properties']['act']['enum']:
                raise ValueError('Invalid conversation act')
            if out.get('content') not in schema['properties']['content']['enum']:
                raise ValueError('Invalid content task')
            if out.get('reference') not in schema['properties']['reference']['enum']:
                issues.append('REFERENCE_IGNORED')
                out['reference'] = 'NONE'
            out['detail'] = out.get('detail') is True
            original_decision = copy.deepcopy(out)
            out = controls.normalize(out, user, s, self.kb, refs)
            self.log('control_normalized', model_decision=original_decision, decision=out)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            valid = False
            issues.append('INTERPRETATION_UNAVAILABLE: ' + type(exc).__name__ + ': ' + str(exc))
            # Keep the current words; do not authorize, decline, end, or invent
            # a historical subject from a malformed/incomplete interpretation.
            out = dict(act='RESPOND', content='CONTENT', reference='NONE', detail=False)
        act = out['act']
        content = out['content']
        selected = out['reference']
        if act == 'RECOMMEND' and content == 'NONE':
            content = 'CONTACT'
        recipient = out.get('recipient', 'NONE')
        if recipient not in ['NONE'] + list(self.kb.people):
            recipient = 'NONE'
            valid = False
            issues.append('INVALID_RECIPIENT')
        topic, topic_valid = consultation.normalized_topic(out.get('handoff_topic'), user)
        # An approval can repeat text from its pending offer. Accept only a
        # literal span of that offer; do not treat it as an unrelated question.
        if (
            pending
            and valid
            and not topic_valid
            and topic
            and act in ('SEND', 'ACCEPT', 'ACCEPT_AND_END')
            and recipient in ('NONE', pending['person'])
            and topic.casefold() in pending['question'].casefold()
        ):
            self.log(
                'pending_reference_reused', request_id=pending['id'], ignored_history_quote=topic
            )
            topic = ''
            topic_valid = True
        permission = (
            {'ACCEPT_AND_END': 'ACCEPT', 'HOLD': 'UNCLEAR'}.get(act, act)
            if pending and act in ('ACCEPT', 'DECLINE', 'DISCUSS', 'HOLD', 'ACCEPT_AND_END')
            else ('NONE' if pending else 'NOT_APPLICABLE')
        )
        unbound = act in ('ACCEPT', 'ACCEPT_AND_END') and not pending
        if unbound:
            permission = 'UNBOUND_ACCEPT'
        if not valid and pending:
            permission = 'UNCLEAR'
        if pending and valid and act in ('SEND', 'ACCEPT', 'ACCEPT_AND_END'):
            if topic_valid and not topic and recipient in ('NONE', pending['person']):
                # Approve the stored task directly. No RAG, contact selection,
                # new request ID, question reconstruction, or second consent vote.
                permission = 'ACCEPT'
            elif not topic_valid:
                permission = 'UNCLEAR'
            elif act in ('ACCEPT', 'ACCEPT_AND_END'):
                # A changed question/recipient requires a new task selection.
                act = 'SEND'
                permission = 'NONE'
        if (
            pending
            and valid
            and act == 'RECOMMEND'
            and content in ('NONE', 'CONTACT')
            and topic_valid
            and not topic
            and recipient in ('NONE', pending['person'])
        ):
            permission = 'DISCUSS'
        duplicate = None
        if (
            not pending
            and valid
            and topic_valid
            and not topic
            and act in ('SEND', 'ACCEPT', 'ACCEPT_AND_END')
            and content in ('NONE', 'CONTACT')
        ):
            duplicate = consultation.submitted_followup(s, recipient)
            if duplicate:
                permission = 'ALREADY_SUBMITTED'
                unbound = False
        purpose = {
            'CONTENT': 'ANSWER',
            'CONTACT': 'CONTACT',
            'CONTENT_AND_CONTACT': 'ANSWER_AND_CONTACT',
            'NONE': 'SOCIAL',
        }[content]
        # A pure instruction to ask a human is an operation, not a request for
        # prose about our capabilities. It cannot be vetoed by the answer writer.
        if act == 'SEND' and permission != 'ACCEPT':
            purpose = 'CONTACT'
        if act == 'RECOMMEND' and out.get('control_source') == 'EXPLICIT_CONTROL_CLAUSE':
            purpose = 'CONTACT'
        declined_followup = bool(unbound and consultation.declined_followup(s))
        recover_unbound = bool(
            unbound
            and not declined_followup
            and s.get('context')
            and content in ('NONE', 'CONTACT')
        )
        if recover_unbound:
            purpose = 'CONTACT'
        if act in ('END', 'ACCEPT_AND_END') and content == 'NONE':
            purpose = 'END'
        if recover_unbound:
            purpose = 'CONTACT'
        bound = context.bind(user, selected, refs)
        if (
            (
                content == 'NONE'
                and act in ('END', 'ACCEPT_AND_END', 'ACCEPT', 'DECLINE', 'DISCUSS', 'HOLD')
            )
            or (permission in ('ACCEPT', 'DISCUSS', 'UNCLEAR') and content in ('NONE', 'CONTACT'))
        ) and not recover_unbound:
            bound = context.bind(user, 'NONE', refs)
            bound['query'] = ''
        if duplicate:
            bound = context.bind(user, 'NONE', refs)
            bound['query'] = ''
        self.log(
            'resolved_request',
            user=user,
            **bound,
            permission=permission,
            purpose=purpose,
            act=act,
            content=content,
            detail=out['detail'],
            source=stage.upper(),
            active_documents=previous.get('documents', []),
            handoff_topic=topic,
            handoff_topic_valid=topic_valid,
            recipient=recipient,
        )
        result = dict(
            **bound,
            permission=permission,
            purpose=purpose,
            act=act,
            content=content,
            detail=out['detail'],
            unbound_accept=unbound,
            resolution_source=stage.upper(),
            recover_unbound=recover_unbound,
            declined_followup=declined_followup,
            decision_valid=valid,
            diagnostics=issues,
            degraded=bool(issues),
            handoff_topic=topic,
            handoff_topic_valid=topic_valid,
            recipient=recipient,
            duplicate_request_id=duplicate,
            handoff_text=out.get('handoff_text', user),
            additional_question=out.get('additional_question', ''),
            control_source=out.get('control_source', 'UNAVAILABLE'),
            warning='; '.join(issues) or None,
        )
        if act in ('END', 'ACCEPT_AND_END') and content == 'NONE' and not unbound:
            result['answer'] = dict(
                parts=[dict(kind='SOCIAL', text='Goodbye. Thank you for visiting.', sources=[])],
                handoff='NONE',
                contact_sources=[],
                end_visit=True,
            )
        return result

    async def read(self, state):
        # Scope inference is never a retrieval gate. A social RESPOND can also
        # reach here; the writer can ignore unrelated records and just greet.
        """Retrieve evidence for the current words and any explicitly resolved reference."""
        issues = list(state.get('diagnostics', []))
        if state['purpose'] == 'CONTACT':
            return await self.read_consultation(state, issues)
        try:
            seconds = self.budget(state, 4)
            extra = state.get('additional_question', '')
            evidence = await asyncio.wait_for(
                self.kb.search(
                    extra or state['query'],
                    [] if extra else state['referenced_documents'],
                    original_query=extra or state['user'],
                    strict_focus=not extra and state['reference_scope'] == 'FOLLOW_UP',
                ),
                seconds,
            )
            if not isinstance(evidence, dict) or not isinstance(evidence.get('sources'), list):
                raise ValueError('Invalid retrieval result')
            if evidence.get('error'):
                issues.append('RETRIEVAL_FALLBACK: ' + evidence['error'])
            options = self.kb.options(evidence['sources'], state['session']['available'])
            handoffs = self.kb.handoff_choices(evidence['sources'])
            questions = {}
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            issues.append('RETRIEVAL_UNAVAILABLE: ' + type(exc).__name__ + ': ' + str(exc))
            evidence = dict(
                sources=[],
                mode='UNAVAILABLE',
                seconds=0,
                focus_documents=[],
                original_query=state['user'],
            )
            options = {}
            handoffs = {}
            questions = {}
        return dict(
            evidence=evidence,
            options=options,
            handoffs=handoffs,
            diagnostics=issues,
            consultation_questions=questions,
            degraded=bool(issues),
            warning='; '.join(issues) or None,
        )

    async def read_consultation(self, state, issues):
        """Commit one semantic question before searching for a human contact."""
        qid, value, issue = consultation.bind_resolved_question(state, self.kb)
        self.log(
            'consultation_binding',
            question_id=qid,
            question=value,
            issue=issue,
            reference_id=state.get('reference_id'),
            handoff_topic=state.get('handoff_topic', ''),
        )
        evidence = dict(
            sources=[],
            mode='NO_BOUND_QUESTION',
            seconds=0,
            focus_documents=[],
            question_scoped=True,
        )
        options = {}
        handoffs = {}
        questions = {}
        try:
            if value:
                found = await asyncio.wait_for(
                    self.kb.search(
                        consultation.search_text(value),
                        value['documents'],
                        original_query=value['question'],
                        strict_focus=qid != 'CURRENT',
                    ),
                    self.budget(state, 4),
                )
                if not isinstance(found, dict) or not isinstance(found.get('sources'), list):
                    raise ValueError('Invalid bound-question retrieval')
                if found.get('error'):
                    issues.append('RETRIEVAL_FALLBACK: ' + found['error'])
                evidence, options, handoffs, questions = consultation.attach_choices(
                    self.kb, {qid: (value, found)}, state['session']['available']
                )
                if state.get('recipient', 'NONE') != 'NONE':
                    handoffs = {
                        k: v for k, v in handoffs.items() if v['person'] == state['recipient']
                    }
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            issues.append('RETRIEVAL_UNAVAILABLE: ' + type(exc).__name__ + ': ' + str(exc))
            evidence.update(mode='UNAVAILABLE')
            options = {}
            handoffs = {}
            questions = {}
        self.log('consultation_candidates', questions=questions, choices=handoffs)
        return dict(
            evidence=evidence,
            options=options,
            handoffs=handoffs,
            diagnostics=issues,
            bound_consultation=value or {},
            consultation_questions=questions,
            contact_issue=issue,
            degraded=bool(issues),
            warning='; '.join(issues) or None,
        )

    @staticmethod
    def unavailable_answer():
        return dict(
            parts=[
                dict(
                    kind='SOCIAL',
                    text='I had trouble generating that answer. You can rephrase it or ask your next question.',
                    sources=[],
                )
            ],
            handoff='NONE',
            contact_sources=[],
            end_visit=False,
        )

    def normalize_answer(self, raw, state, partial=False):
        """Validate generated parts and consultation choices against this turn's evidence."""
        rows = {r['id']: r for r in state['evidence']['sources']}
        values = raw.get('parts', raw.get('answer', [])) if isinstance(raw, dict) else raw
        parts, issues = usable_parts(values, set(rows))
        # Older servers/fixtures may still return the removed header. Treat a
        # contradiction as unverified metadata, never as grounds to delete text.
        if isinstance(raw, dict) and raw.get('coverage') == 'MISSING':
            if not parts:
                parts = [
                    dict(
                        kind='UNKNOWN',
                        text='I do not have that detail in the available lab records.',
                        sources=[],
                    )
                ]
            for part in parts:
                if part['kind'] == 'LAB':
                    part.update(kind='UNVERIFIED', sources=[])
                    issues.append('CONFLICTING_LEGACY_COVERAGE')
        if isinstance(raw, dict) and raw.get('visit_end') is True:
            issues.append('ANSWER_END_FLAG_IGNORED')
        action = raw.get('action', 'NONE') if isinstance(raw, dict) and not partial else 'NONE'
        if partial and isinstance(raw, dict) and raw.get('action', 'NONE') != 'NONE':
            issues.append('PARTIAL_ACTION_DISCARDED')
        normalized = dict(parts=parts, handoff='NONE', contact_sources=[], end_visit=False)
        if action != 'NONE':
            try:
                # Actions remain strict, but their failure cannot throw away text.
                checked = self.validate(dict(parts=[], action=action, visit_end=False), state)
                normalized.update({k: v for k, v in checked.items() if k != 'parts'})
            except (ValueError, TypeError, KeyError):
                issues.append('INVALID_ACTION_DISCARDED')
        return normalized, issues

    async def answer(self, state):
        """Generate an evidence-attributed response; retain only usable parts after failure."""
        s = state['session']
        handled = state['permission'] in (
            'ACCEPT',
            'DECLINE',
            'DISCUSS',
            'UNCLEAR',
            'UNBOUND_ACCEPT',
        )
        schema = answer_schema(
            state['handoffs'],
            [r['id'] for r in state['evidence']['sources']],
            allow_actions=False,
            allow_send=False,
            detail=state['detail'],
        )
        schema['properties']['parts']['minItems'] = 1
        answer_user = state.get('additional_question') or state['user']
        packet = dict(
            visitor_name=s['name'],
            latest_visitor_message=answer_user,
            resolved_visitor_request=state['query'],
            response_style='DETAIL' if state['detail'] else 'BRIEF',
            history_reference_hint=state['reference'],
            sources=self.kb.prompt_sources(state['evidence']['sources']),
            supervisor_choices={},
            retrieval_status=state['evidence']['mode'],
        )
        # An explicit prior reference can explain a pronoun, never override the
        # current input. Do not pass an entire conversation as factual evidence.
        if state['reference_id'] != 'NONE':
            previous = s.get('context') or {}
            packet['referenced_exchange'] = {
                k: previous.get(k, '')[:700] for k in ('user', 'assistant')
            }
        if s['declined']:
            packet['declined_contacts'] = s['declined'][-3:]
        if handled:
            packet['handled_offer_reply'] = state['permission']
            packet['consultation_note'] = (
                'The controller handles the OLD offer. Answer ONLY the additional information request, without discussing supervisor actions or capabilities.'
            )
        if state.get('consultation_prepared'):
            packet['consultation_note'] = (
                'The controller separately handles the consultation requested in this turn. Answer ONLY the additional information request. Do not repeat, authorize, change or claim completion of the consultation.'
            )
        messages = [
            dict(
                role='system',
                content=with_schema(ANSWER, schema)
                + '\nCURRENT INPUT:\n'
                + json.dumps(packet, ensure_ascii=False, separators=(',', ':')),
            ),
            dict(role='user', content=answer_user),
        ]
        issues = list(state.get('diagnostics', []))
        partial = False
        try:
            raw = await self.model.generate(
                messages, schema, self.budget(state, 12), 430 if state['detail'] else 280, 'answer'
            )
            normalized, new_issues = self.normalize_answer(raw, state)
            issues.extend(new_issues)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            partial = True
            issues.append('ANSWER_INTERRUPTED: ' + type(exc).__name__ + ': ' + str(exc))
            raw = getattr(exc, 'partial', '')
            # Even an invalid JSON finish can retain completed part objects.
            # A plain-text finish is retained as UNVERIFIED; no actions recovered.
            if isinstance(exc, GenerationError) and exc.recoverable:
                parts, new_issues = recover_usable_parts(
                    raw, {r['id'] for r in state['evidence']['sources']}
                )
                if not parts and raw.strip() and not raw.lstrip().startswith(('{', '[', '```')):
                    # Only fully completed plain responses, not cut-off fragments.
                    if getattr(exc, 'complete_text', False):
                        parts, new_issues = usable_parts(raw, set())
                issues.extend(new_issues)
            else:
                parts = []
            normalized = dict(parts=parts, handoff='NONE', contact_sources=[], end_visit=False)
        unavailable = not normalized['parts'] and normalized['handoff'] == 'NONE'
        if unavailable:
            normalized = self.unavailable_answer()
            issues.append('NO_USABLE_ANSWER')
        return dict(
            answer=normalized,
            coverage=None,
            partial=partial and not unavailable,
            unavailable=unavailable,
            degraded=bool(issues),
            diagnostics=issues,
            warning='; '.join(issues) or None,
        )

    async def contact(self, state):
        """A failed choice keeps the conversation open; never substitute a person."""
        schema = consultation.selection_schema(
            state['handoffs'],
            state.get('consultation_questions', {}),
            consultation.send_allowed(state),
        )
        packet = consultation.prompt_packet(state, self.kb)
        issues = list(state.get('diagnostics', []))
        contact_issue = state.get('contact_issue')
        try:
            documented = consultation.documented_contact(state)
            selection_source = 'MODEL'
            verb = 'ASK:' if consultation.send_allowed(state) else 'OFFER:'
            if documented and len(state['handoffs']) == 1:
                raw = {'action': verb + documented}
                selection_source = 'DOCUMENT_CONTACT'
            elif state['handoffs']:
                messages = [
                    dict(
                        role='system',
                        content=with_schema(consultation.CONTACT_PROMPT, schema)
                        + '\nCURRENT RECORDS:\n'
                        + json.dumps(packet, ensure_ascii=False, separators=(',', ':')),
                    ),
                    dict(role='user', content=state['user']),
                ]
                raw = await self.model.generate(
                    messages, schema, self.budget(state, 5), 32, 'select_contact'
                )
            else:
                raw = {'action': 'NONE'}
            if isinstance(raw, dict) and raw.get('action') == 'NONE' and documented:
                raw = {'action': verb + documented}
                selection_source = 'DOCUMENT_CONTACT_AFTER_MODEL_NONE'
            # Contact selection owns only the choice, never authorization. Even
            # a complete response using the opposite verb cannot change intent.
            if (
                isinstance(raw, dict)
                and isinstance(raw.get('action'), str)
                and ':' in raw['action']
            ):
                proposed, key = raw['action'].split(':', 1)
                if proposed in ('ASK', 'OFFER') and key in state['handoffs']:
                    raw = dict(raw, action=verb + key)
            action, selection_issue = consultation.checked_selection(raw, state)
            contact_issue = contact_issue or selection_issue
            choice = state['handoffs'].get(action.split(':', 1)[1], {}) if ':' in action else {}
            self.log(
                'consultation_selection',
                selection=raw,
                source=selection_source,
                issue=contact_issue,
                accepted_action=action,
                bound_question=choice.get('question_id'),
                bound_person=choice.get('person'),
                bound_document=choice.get('document'),
            )
            raw = {'action': action}
            normalized, new_issues = self.normalize_answer(raw, state)
            issues.extend(new_issues)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            issues.append('CONTACT_UNAVAILABLE: ' + type(exc).__name__ + ': ' + str(exc))
            normalized = dict(parts=[], handoff='NONE', contact_sources=[], end_visit=False)
        if normalized['handoff'] == 'NONE':
            if issues:
                text = 'I could not prepare that consultation this time. Your question is saved; you can try again or ask something else.'
            elif contact_issue in (
                'QUESTION_REQUIRED',
                'CURRENT_TOPIC_REQUIRED',
                'QUESTION_CHOICE_MISMATCH',
                'INVALID_QUESTION_SELECTION',
            ):
                text = 'What question or topic would you like me to ask the supervisor about?'
            elif state.get('bound_consultation'):
                text = 'I have your question, but I could not identify a relevant supervisor from the available lab records. You can name the person you want to ask.'
            else:
                text = 'Which question would you like me to take to a supervisor? You can also name the person you want to ask.'
            normalized['parts'] = [dict(kind='SOCIAL', text=text, sources=[])]
        return dict(
            answer=normalized,
            partial=False,
            unavailable=bool(issues),
            diagnostics=issues,
            contact_issue=contact_issue,
            consultation_prepared=normalized['handoff'] != 'NONE',
            degraded=bool(issues),
            warning='; '.join(issues) or None,
        )

    async def extra_answer(self, state):
        """Answer an extra question after fixing the consultation's recipient.

        Contact evidence and question packets remain immutable. Answer evidence
        uses a separate ID namespace, and this writer has no contact actions.
        A failed extra answer cannot silently cancel an authorized consultation.
        """
        extra = state.get('additional_question') or state['user']
        auxiliary = dict(
            state,
            **context.bind(extra, 'NONE', {}),
            purpose='ANSWER',
            permission='DISCUSS',
            consultation_prepared=True,
        )
        auxiliary['user'] = extra
        retrieved = await self.read(auxiliary)
        evidence = copy.deepcopy(retrieved['evidence'])
        for index, row in enumerate(evidence['sources'], 1):
            row['id'] = 'A' + str(index)
        retrieved.update(evidence=evidence, options={}, handoffs={})
        auxiliary.update(retrieved)
        answered = await self.answer(auxiliary)
        combined = copy.deepcopy(state['answer'])
        combined['parts'] += answered['answer']['parts']
        merged = dict(
            state['evidence'],
            sources=state['evidence']['sources'] + evidence['sources'],
            seconds=round(state['evidence'].get('seconds', 0) + evidence.get('seconds', 0), 4),
            additional_answer_mode=evidence['mode'],
            original_query=extra,
        )
        return dict(
            answer=combined,
            evidence=merged,
            partial=answered['partial'],
            diagnostics=answered['diagnostics'],
            degraded=answered['degraded'],
            warning=answered['warning'],
        )

    @staticmethod
    def validate(raw, state):
        """Check a proposed handoff against the current turn and available people."""
        if not isinstance(raw, dict) or set(raw) != {'parts', 'action', 'visit_end'}:
            raise ValueError('Incomplete answer fields')
        if not isinstance(raw['parts'], list) or len(raw['parts']) > 3:
            raise ValueError('Invalid answer parts')
        rows = {r['id']: r for r in state['evidence']['sources']}
        parts = [decode_part(part, set(rows)) for part in raw['parts']]
        if sum(len(p['text']) for p in parts) > 5500:
            raise ValueError('Answer too long')
        if type(raw['visit_end']) is not bool:
            raise ValueError('Invalid visit_end')
        action = raw['action']
        handoff = 'NONE'
        ids = []
        choice = None
        allow_actions = (
            state.get('purpose') == 'CONTACT'
            and state.get('decision_valid', True)
            and (
                state.get('recover_unbound')
                or state.get('permission')
                not in ('ACCEPT', 'DECLINE', 'DISCUSS', 'UNCLEAR', 'UNBOUND_ACCEPT')
            )
        )
        allowed = answer_schema(
            state['handoffs'],
            list(rows),
            allow_actions=allow_actions,
            allow_send=state.get('act') == 'SEND',
        )['properties']['action']['enum']
        if state.get('purpose') == 'CONTACT' and allow_actions:
            allowed = consultation.selection_schema(
                state['handoffs'],
                state.get('consultation_questions', {}),
                consultation.send_allowed(state),
            )['properties']['action']['enum']
        if not isinstance(action, str) or action not in allowed:
            raise ValueError('Unknown supervisor choice')
        if action != 'NONE':
            act, choice = action.split(':', 1)
            bound = state['handoffs'][choice]
            ids = list(bound['source_ids'])
            person = bound['person']
            if not ids or any(
                i not in rows
                or person not in rows[i]['contacts']
                or rows[i]['document'] != bound['document']
                or rows[i]['origin'] == 'ORGANIZATION'
                for i in ids
            ):
                raise ValueError('Invalid source-owned supervisor choice')
            handoff = act + ':' + person
        if not raw['parts'] and handoff == 'NONE' and not raw['visit_end']:
            raise ValueError('Empty answer')
        result = dict(
            parts=parts,
            handoff=handoff,
            contact_sources=ids,
            end_visit=raw['visit_end'],
            choice_id=choice,
        )
        if choice and state['handoffs'][choice].get('question_id'):
            qid = state['handoffs'][choice]['question_id']
            result['question_packet'] = copy.deepcopy(state['consultation_questions'][qid])
            result['question_id'] = qid
        return result

    def request(self, state):
        """Build a request record bound to the visitor question and selected contact."""
        raw = state['answer']
        person = raw['handoff'].split(':', 1)[1]
        option = state['options'][person]
        ids = set(raw['contact_sources'])
        evidence = [r for r in option['evidence'] if r['source_id'] in ids]
        packet = raw.get('question_packet')
        question = (
            consultation.render(packet, state['user'])
            if packet
            else context.request_question(state, evidence)
        )
        record = dict(
            id=uuid.uuid4().hex[:10],
            person=person,
            name=option['name'],
            question=question,
            question_context=copy.deepcopy(packet),
            question_id=raw.get('question_id'),
            visitor_words=state['user'],
            discussion=[],
            documents=list(dict.fromkeys(r['document'] for r in evidence)),
            evidence=evidence,
            status='OFFERED',
            offer_text='Would you like me to ask '
            + option['name']
            + ' about that and bring back their answer?',
        )
        if packet and packet.get('needs_question_confirmation'):
            topic = (
                (' Its recorded topic is ' + '; '.join(packet['subjects']) + '.')
                if packet.get('subjects')
                else ''
            )
            record['offer_text'] = (
                'Your earlier question was: '
                + packet['question']
                + topic
                + ' Should I ask '
                + option['name']
                + ' that question?'
            )
        record['task_key'] = consultation.task_key(record)
        return record

    @staticmethod
    def submit(record, s, user, messages):
        """Mark the bound request submitted and produce its delivery receipt."""
        if record['person'] not in s['available']:
            record['status'] = 'UNAVAILABLE'
            messages.append(
                record['name']
                + ' is unavailable in this session, so I have not submitted the request.'
            )
            return None
        record.update(status='SUBMITTED', consent_text=user)
        messages.append(
            'In this text test, your request to '
            + record['name']
            + ' is submitted. Use /reply '
            + record['id']
            + ' TEXT to simulate a reply.'
        )
        return dict(id=record['id'], person=record['person'], status='SUBMITTED')

    async def finalize(self, state):
        """Construct the proposed response/session after applying explicit turn controls."""
        s = copy.deepcopy(state['session'])
        permission = state['permission']
        pending = s.get('pending')
        raw = state.get(
            'answer', dict(parts=[], handoff='NONE', contact_sources=[], end_visit=False)
        )
        # The interpreter may label an approval SEND. Selecting the PENDING
        # task still submits that immutable offer, not a newly reconstructed one.
        q = raw.get('question_packet') or {}
        if (
            pending
            and state.get('decision_valid')
            and state['act'] == 'SEND'
            and raw['handoff'] == 'ASK:' + pending['person']
            and q.get('pending_request_id') == pending['id']
        ):
            permission = 'ACCEPT'
        elif (
            pending
            and state.get('decision_valid')
            and raw['handoff'] == 'OFFER:' + pending['person']
            and q.get('pending_request_id') == pending['id']
        ):
            permission = 'DISCUSS'
        partial = state.get('partial', False)
        messages = []
        receipt = None
        existing_id = state.get('duplicate_request_id')
        existing = next(
            (r for r in s['requests'] if r['id'] == existing_id and r['status'] == 'SUBMITTED'),
            None,
        )
        if existing:
            messages.append('That request is already submitted in this text test.')
            self.log(
                'consultation_duplicate',
                request_id=existing['id'],
                new_request_created=False,
                source='STORED_TASK',
            )
        if (
            state.get('decision_valid')
            and not state.get('unbound_accept')
            and state['act'] in ('END', 'ACCEPT_AND_END')
        ):
            raw = dict(raw, end_visit=True)
        effective_handoff = 'NONE'
        effective_contacts = {}
        effective_choice = None

        def pending_sources(record):
            # Source IDs are local to a retrieval. Qualify an older offer's
            # IDs rather than misrepresenting them as this turn's S1/S2 etc.
            return {
                record['id'] + '/' + r['source_id']: r['passage_id']
                for r in record.get('evidence', [])
                if r.get('passage_id')
            }

        if state.get('unbound_accept') and not state.get('recover_unbound'):
            messages.append(
                'Okay.'
                if state.get('declined_followup')
                else 'What question would you like me to take to a supervisor?'
            )
        elif not pending and state['act'] in ('DECLINE', 'DISCUSS', 'HOLD'):
            messages.append(
                'Okay, I will not send anything. What else would you like to ask?'
                if state['act'] == 'DECLINE'
                else 'What would you like me to ask a supervisor?'
            )
        if pending and not state.get('availability_query'):
            record = next((r for r in s['requests'] if r['id'] == pending['id']), None)
            if not record:
                s['pending'] = None
                messages.append(
                    'I no longer have the complete pending request, so I have not sent it. Please state the question again.'
                )
                state = dict(
                    state,
                    diagnostics=state.get('diagnostics', []) + ['MISSING_PENDING_RECORD'],
                    warning='Missing pending request; no send was made.',
                )
            elif permission == 'ACCEPT':
                receipt = self.submit(record, s, state['user'], messages)
                s['pending'] = None
                effective_handoff = ('ASK:' if receipt else 'UNAVAILABLE:') + record['person']
                effective_contacts = pending_sources(record)
            elif permission == 'DECLINE':
                record['status'] = 'DECLINED'
                s['pending'] = None
                s['declined'].append(
                    dict(person=record['person'], documents=record.get('documents', []))
                )
                s['declined'] = s['declined'][-8:]
                messages.append('Okay, I will not send that request.')
            elif permission == 'DISCUSS':
                messages.append(
                    record['name']
                    + ' is the contact I offered for that question. I have not sent it. '
                    + record['offer_text']
                )
                effective_handoff = 'OFFER:' + record['person']
                effective_contacts = pending_sources(record)
            elif permission == 'UNCLEAR':
                messages.append('I have not sent it. Do you want me to ask ' + record['name'] + '?')
            else:
                if state.get('unavailable') or not state.get('decision_valid'):
                    messages.append('Your supervisor offer is still pending; I have not sent it.')
                else:
                    record['status'] = 'EXPIRED'
                    s['pending'] = None
        handoff = raw['handoff']
        prior = existing
        recovered_offer = state.get('recover_unbound') and handoff.startswith('OFFER:')
        if (
            handoff != 'NONE'
            and (not partial or state.get('consultation_prepared'))
            and not raw['end_visit']
            and (
                recovered_offer
                or permission not in ('ACCEPT', 'DECLINE', 'DISCUSS', 'UNCLEAR', 'UNBOUND_ACCEPT')
            )
        ):
            r = self.request(state)
            last = s['history'][-1] if s['history'] else {}
            effective_handoff = handoff
            effective_choice = raw.get('choice_id')
            effective_contacts = {
                row['id']: row['passage_id']
                for row in state['evidence']['sources']
                if row['id'] in raw['contact_sources']
            }
            prior = next(
                (
                    v
                    for v in s['requests']
                    if v['status'] == 'SUBMITTED'
                    and v['person'] == r['person']
                    and (
                        (r.get('task_key') and consultation.task_key(v) == r['task_key'])
                        or (
                            v['id'] == last.get('submitted_request_id')
                            and v.get('visitor_words', v['question']) == state['user']
                        )
                    )
                ),
                None,
            )
            if prior:
                messages.append('That request is already submitted in this text test.')
                self.log(
                    'consultation_duplicate',
                    request_id=prior['id'],
                    task_key=r.get('task_key'),
                    new_request_created=False,
                )
            elif r['person'] not in s['available']:
                effective_handoff = 'UNAVAILABLE:' + r['person']
                messages.append(
                    r['name']
                    + ' is the selected contact but is unavailable in this session. No request was sent.'
                )
            elif handoff.startswith('ASK:'):
                s['requests'].append(r)
                receipt = self.submit(r, s, state['user'], messages)
            else:
                s['requests'].append(r)
                s['pending'] = copy.deepcopy(r)
                messages.append(r['offer_text'])
        core, basis, ids = render(raw['parts'])
        evidence = state.get(
            'evidence', dict(sources=[], mode='NOT_REQUESTED', seconds=0, focus_documents=[])
        )
        byid = {r['id']: r for r in evidence['sources']}
        passages = [byid[x]['passage_id'] for x in ids]
        if partial:
            messages.append(
                'I reached the response limit; this is the completed part of the answer.'
            )
            if s.get('pending'):
                messages.append('Your supervisor offer is still pending; I have not sent it.')
        if raw['end_visit'] and not core:
            core = 'Goodbye. You can ask another question whenever you are ready.'
        delivery = (
            messages + [core]
            if state['purpose'] == 'END' or permission == 'ACCEPT'
            else [core] + messages
        )
        output = '\n\n'.join(x for x in delivery if x)
        if not output:
            raise ValueError('No deliverable reply')
        # A request's selected subject is not overwritten by whatever subject
        # the answer happens to mention. This contains an answer error instead
        # of converting it into the next turn's ground truth.
        if (
            state['query']
            and state['purpose'] != 'CONTACT'
            and (state['act'] != 'SEND' or permission == 'ACCEPT')
            and (any(p['kind'] != 'SOCIAL' for p in raw['parts']) or handoff != 'NONE')
        ):
            kinds = {p['kind'] for p in raw['parts']}
            used_docs = list(
                dict.fromkeys(
                    byid[i]['document']
                    for i in ids
                    if i in byid
                    and byid[i]['origin'] != 'ORGANIZATION'
                    and byid[i].get('kind') != 'organization'
                )
            )
            contact_docs = list(
                dict.fromkeys(byid[i]['document'] for i in raw['contact_sources'] if i in byid)
            )
            previous = s.get('context') or {}
            remembered_user = state.get('additional_question') or state['user']
            explicit = self.kb.entities(remembered_user)
            inherited = [
                d
                for d in state['referenced_documents']
                if d
                in previous.get(
                    'anchor_documents',
                    self.kb.entities(previous.get('request_text', previous.get('user', ''))),
                )
            ]
            anchor = explicit or inherited
            docs = anchor or contact_docs or (self.kb.entities(core) if 'LAB' in kinds else [])
            if not docs and 'LAB' in kinds and len(used_docs) == 1:
                docs = used_docs
            if not docs and 'UNKNOWN' in kinds:
                docs = state['referenced_documents']
            docs = list(dict.fromkeys(docs))[:3]
            request_docs = anchor or (contact_docs if state['purpose'] == 'CONTACT' else [])
            s['context'] = dict(
                user=remembered_user,
                query=state['query'],
                request_text=(
                    remembered_user if state.get('additional_question') else state['request_text']
                ),
                related_requests=(
                    [] if state.get('additional_question') else state['related_requests']
                ),
                request_documents=request_docs,
                assistant=core or output,
                passages=passages,
                documents=docs,
                anchor_documents=anchor,
                source='DELIVERED_PARTIAL_MODEL_ANSWER' if partial else 'DELIVERED_MODEL_ANSWER',
                reference_hypothesis=state['reference'],
            )
        # A contact operation must not replace the substantive question with
        # "ask someone" or with the text of its acknowledgement/capability reply.
        remembered = raw.get('question_packet') if handoff != 'NONE' else None
        if (
            not remembered
            and state['purpose'] == 'CONTACT'
            and state.get('bound_consultation', {}).get('origin') == 'CURRENT'
        ):
            remembered = state['bound_consultation']
        if remembered:
            q = remembered
            old = s.get('context') or {}
            s['context'] = dict(
                user=q['question'],
                query=consultation.search_text(q),
                request_text=q['question'],
                related_requests=q['related_questions'],
                request_documents=q['documents'],
                assistant=q.get('previous_assistant_answer', ''),
                passages=[],
                documents=q['documents'],
                anchor_documents=q['documents'],
                source='CONSULTATION_QUESTION',
                reference_hypothesis=None,
            )
        if state.get('unavailable') and state['purpose'] != 'CONTACT':
            named = self.kb.entities(state['user'])
            s['last_unanswered'] = state['user']
            old = s.get('context') or {}
            anchored = named or [
                d
                for d in state.get('referenced_documents', [])
                if d in old.get('anchor_documents', [])
            ]
            s['context'] = dict(
                user=state['user'],
                query=state['query'],
                request_text=state['user'],
                related_requests=state.get('related_requests', []),
                documents=anchored,
                anchor_documents=anchored,
                request_documents=anchored,
                assistant='',
                passages=[],
                source='UNANSWERED_VISITOR_REQUEST',
            )
        else:
            s.pop('last_unanswered', None)
        # Declining a consultation changes its request record, not the topic.
        # Pronouns in the next information question still refer to that topic.
        if raw['end_visit']:
            s['ended'] = True
            s['ended_by'] = 'MODEL'
            s['pending'] = None
            s['context'] = None
            s['declined'] = []
            s['epoch'] += 1
            for r in s['requests']:
                if r['status'] == 'OFFERED':
                    r['status'] = 'EXPIRED'
        s['history'].append(
            dict(
                user=state['user'],
                assistant=output,
                passages=passages,
                basis=basis,
                submitted_request_id=receipt['id'] if receipt else (prior['id'] if prior else None),
            )
        )
        s['history'] = s['history'][-4:]
        return dict(
            result=dict(
                answer=output,
                parts=raw['parts'],
                session=s,
                basis=basis,
                sources={i: byid[i]['passage_id'] for i in ids},
                receipt=receipt,
                permission=permission,
                handoff=effective_handoff,
                proposed_handoff=handoff,
                proposed_supervisor_choice=raw.get('choice_id'),
                existing_request_id=prior['id'] if prior else None,
                resolved_question=state['query'],
                focus_documents=(s.get('context') or {}).get('documents', []),
                anchor_documents=(s.get('context') or {}).get('anchor_documents', []),
                focus_status=(
                    'EXPLICIT_OR_INHERITED'
                    if (s.get('context') or {}).get('anchor_documents')
                    else 'CANDIDATES_ONLY'
                ),
                original_question=state['user'],
                reference_id=state['reference_id'],
                reference=state['reference'],
                control_source=state.get('control_source'),
                reference_scope=state['reference_scope'],
                purpose=state['purpose'],
                act=state['act'],
                content=state['content'],
                coverage=state.get('coverage'),
                response_style='DETAIL' if state['detail'] else 'BRIEF',
                request_text=state['request_text'],
                related_requests=state['related_requests'],
                request_documents=(s.get('context') or {}).get('request_documents', []),
                input_preserved=state['input_preserved'],
                supervisor_choice=effective_choice,
                contact_sources=effective_contacts,
                retrieval_original_query=evidence.get('original_query'),
                retrieval_documents=list(dict.fromkeys(r['document'] for r in evidence['sources'])),
                retrieval_scope=evidence.get('scope_mode'),
                current_query_searched_independently=evidence.get(
                    'current_query_searched_independently'
                ),
                exclusive_document_filter=evidence.get('exclusive_document_filter'),
                required_current_passages=evidence.get('required_current_passages'),
                delivered_current_passages=evidence.get('delivered_current_passages'),
                current_evidence_retained=evidence.get('current_evidence_retained'),
                retrieval_mode=evidence['mode'],
                retrieval_s=evidence['seconds'],
                partial=partial,
                warning=state.get('warning'),
                error=None,
                diagnostics=state.get('diagnostics', []),
                degraded=bool(state.get('diagnostics')),
                outcome=(
                    'UNAVAILABLE'
                    if state.get('unavailable')
                    else ('PARTIAL' if partial else 'COMPLETE')
                ),
                ready_for_next_turn=True,
            )
        )

    async def turn(self, session, user):
        """Serialize one turn and enforce its deadline without mutating the caller's session."""
        if session['ended'] and session.get('ended_by') != 'MODEL':
            raise ValueError('Start /new after the operator departure event')
        if not user.strip() or len(user) > 3500:
            raise ValueError('Enter between 1 and 3500 characters')
        if self.lock.locked():
            raise ValueError('One visitor turn is already running')
        async with self.lock:
            start = time.monotonic()
            calls = self.model.calls
            working = copy.deepcopy(session)
            # A model-generated goodbye is not a physical departure event.
            # A visitor who continues typing can continue the same text session.
            working.update(ended=False, ended_by=None)
            initial = dict(
                user=user,
                session=working,
                until=start + self.deadline,
                **context.bind(user, 'NONE', {}),
                permission='UNCLEAR' if working.get('pending') else 'NOT_APPLICABLE',
                purpose='ANSWER',
                act='RESPOND',
                content='CONTENT',
                detail=False,
                decision_valid=False,
                diagnostics=[],
                evidence=dict(sources=[], mode='NOT_REQUESTED', seconds=0, focus_documents=[]),
                options={},
                handoffs={},
            )
            self._latest = initial
            try:
                graph_state = await asyncio.wait_for(self.graph.ainvoke(initial), self.deadline)
                out = graph_state['result']
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # Unexpected stage/deadline failure still produces a deliverable
                # reply. Valid earlier consent is independent of answer failure.
                last = dict(self._latest)
                issues = last.get('diagnostics', []) + [
                    'TURN_RECOVERY: ' + type(exc).__name__ + ': ' + str(exc)
                ]
                recovery_answer = self.unavailable_answer()
                if (
                    last.get('consultation_prepared')
                    and last.get('answer', {}).get('handoff', 'NONE') != 'NONE'
                ):
                    recovery_answer = dict(last['answer'], parts=recovery_answer['parts'])
                last.update(
                    answer=recovery_answer,
                    partial=False,
                    unavailable=recovery_answer.get('handoff', 'NONE') == 'NONE',
                    degraded=True,
                    diagnostics=issues,
                    warning='; '.join(issues),
                )
                try:
                    out = (await self.finalize(last))['result']
                except Exception as final_exc:
                    out = dict(
                        answer='I had trouble with that turn. Your session is still open; you can ask another question.',
                        session=copy.deepcopy(session),
                        parts=[],
                        basis=None,
                        sources={},
                        receipt=None,
                        partial=False,
                        error=type(final_exc).__name__ + ': ' + str(final_exc),
                        warning='; '.join(issues),
                        outcome='UNAVAILABLE',
                        degraded=True,
                        ready_for_next_turn=True,
                    )
            out.update(
                seconds=round(time.monotonic() - start, 3), model_calls=self.model.calls - calls
            )
            self.log('turn_result', user=user, **out)
            return out
