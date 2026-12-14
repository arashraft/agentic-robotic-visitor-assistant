"""Bind a human consultation to visitor words, independently of answer prose.

The model chooses a question/contact pair. Python owns the immutable packet and
delivery state; retrieved titles can never replace the selected visitor question.
"""

import copy
import hashlib
import json


def normalized_topic(raw, user):
    """Decode an absent schema field, not the meaning of visitor language.

    Older prompts produced empty strings or the enum sentinel NONE; the current
    schema permits JSON null. All three represent the same absent value.
    """
    if raw is None or (isinstance(raw, str) and raw.strip().upper() in ('', 'NONE', 'NULL')):
        return '', True
    if not isinstance(raw, str):
        return '', False
    value = raw.strip()
    return value, value.casefold() in user.casefold()


def documented_contact(state):
    """A contact listed on the already-bound document is known, not guessed.

    This cannot route a general search to its first hit. It requires one exact
    document in the bound question and source-owned eligible choices for it.
    Explicit recipient filtering has already occurred. Availability is only a
    tie-break among contacts documented for that same subject.
    """
    packet = state.get('bound_consultation') or {}
    docs = list(dict.fromkeys(packet.get('documents', [])))
    if len(docs) != 1:
        return None
    rows = {r['id']: r for r in state.get('evidence', {}).get('sources', [])}
    choices = []
    for key, choice in state.get('handoffs', {}).items():
        ids = choice.get('source_ids', [])
        if choice.get('document') != docs[0] or not ids:
            continue
        if all(
            i in rows
            and rows[i]['document'] == docs[0]
            and choice['person'] in rows[i]['contacts']
            and rows[i]['origin'] != 'ORGANIZATION'
            for i in ids
        ):
            choices.append(key)
    if not choices:
        return None
    present = [
        k for k in choices if state['handoffs'][k]['person'] in state['session']['available']
    ]
    return (present or choices)[0]


def submitted_followup(session, recipient='NONE'):
    """Find the submitted task for the active question without recreating it."""
    return recorded_followup(session, recipient, 'SUBMITTED')


def declined_followup(session):
    """A bare acknowledgement cannot resurrect a declined consultation."""
    return recorded_followup(session, 'NONE', 'DECLINED')


def recorded_followup(session, recipient, status):
    active = session.get('context') or {}
    question = active.get('request_text', active.get('user', ''))
    if not question:
        return None
    related = active.get('related_requests', [])
    docs = active.get('request_documents', active.get('documents', []))
    for record in reversed(session.get('requests', [])):
        packet = record.get('question_context') or {}
        if (
            record.get('status') == status
            and recipient in ('NONE', record.get('person'))
            and packet.get('question') == question
            and packet.get('related_questions', []) == related
            and packet.get('documents', []) == docs
        ):
            return record['id']
    return None


def packet(question, related=(), documents=(), knowledge=None, origin='CURRENT', answer=''):
    """Bind a consultation to visitor-owned words, reference IDs and document IDs."""
    docs = list(dict.fromkeys(documents))[:3]
    titles = [r['title'] for r in knowledge.topic_names(docs)] if knowledge else []
    return dict(
        question=question,
        related_questions=list(dict.fromkeys(x for x in related if x and x != question))[:2],
        documents=docs,
        subjects=titles,
        origin=origin,
        previous_assistant_answer=answer[:700],
    )


def questions(state, knowledge):
    # CURRENT is a separate source of words, never a mixture with an inferred
    # reference. A wrong resolver reference must not contaminate a new request.
    current_text = state.get('handoff_text') or state['user']
    current = packet(current_text, documents=knowledge.entities(current_text), knowledge=knowledge)
    options = {'CURRENT': current}
    old = state['session'].get('context') or {}
    prior = old.get('request_text', old.get('user', ''))
    if prior and prior != state['user']:
        options['SAVED'] = packet(
            prior,
            old.get('related_requests', []),
            old.get('request_documents') or old.get('anchor_documents') or old.get('documents', []),
            knowledge,
            'SAVED',
            old.get('assistant', ''),
        )
    pending = state['session'].get('pending')
    if pending:
        value = copy.deepcopy(pending.get('question_context')) or packet(
            pending['question'], documents=pending.get('documents', []), knowledge=knowledge
        )
        value.update(
            origin='PENDING', pending_request_id=pending['id'], pending_person=pending['person']
        )
        options['PENDING'] = value
        saved = options.get('SAVED')
        if saved and all(
            saved.get(k) == value.get(k) for k in ('question', 'documents', 'related_questions')
        ):
            # Do not give the model two identities for the very same offered
            # question. An approval must reuse its pending task ID.
            options.pop('SAVED')
    return options


def selection_schema(choices, questions, allow_send):
    """The question is already bound; this call chooses only its contact."""
    # Intention is owned by resolve; the contact model cannot reverse it.
    verbs = ('ASK',) if allow_send else ('OFFER',)
    properties = dict(
        action=dict(
            type='string', enum=['NONE'] + [verb + ':' + key for key in choices for verb in verbs]
        )
    )
    return dict(
        type='object', additionalProperties=False, properties=properties, required=list(properties)
    )


def checked_selection(raw, state):
    """Validate provenance, not natural language with keyword rules.

    The model judges whether a topic is supplied. The executor cannot manufacture
    a question from a retrieved biography or from an unbound contact instruction.
    Missing/invalid selections produce a clarification and leave the visit open.
    """
    if not isinstance(raw, dict):
        return 'NONE', 'INVALID_QUESTION_SELECTION'
    action = raw.get('action', 'NONE')
    if action == 'NONE':
        known = state.get('bound_consultation')
        return action, 'CONTACT_REQUIRED' if known else 'QUESTION_REQUIRED'
    if not isinstance(action, str) or ':' not in action:
        return 'NONE', 'INVALID_QUESTION_SELECTION'
    choice = state['handoffs'].get(action.split(':', 1)[1], {})
    qid = choice.get('question_id')
    if qid not in state.get('consultation_questions', {}):
        return 'NONE', 'INVALID_QUESTION_SELECTION'
    bound = state.get('bound_consultation')
    if not bound or state['consultation_questions'][qid] != bound:
        return 'NONE', 'INVALID_QUESTION_SELECTION'
    return action, None


def bind_resolved_question(state, knowledge):
    """Use the interpreter's semantic result once, before contact retrieval.

    No contact model may choose a different question after retrieval. A current
    topical quote outranks a stale reference. Without a current subject, only an
    explicitly resolved follow-up or the existing pending task may supply context.
    """
    if not state.get('decision_valid', True) or not state.get('handoff_topic_valid', True):
        return None, None, 'INVALID_QUESTION_SELECTION'
    options = questions(state, knowledge)
    topic = state.get('handoff_topic', '')
    if topic:
        value = options['CURRENT']
        value['topic_quote'] = topic
        return 'CURRENT', value, None
    if 'PENDING' in options:
        value = options['PENDING']
        recipient = state.get('recipient', 'NONE')
        if recipient not in ('NONE', value.get('pending_person')):
            # Same question, deliberately different recipient. Do not mutate the
            # existing offer and do not bind its recipient to the new request.
            value = copy.deepcopy(value)
            value['origin'] = 'SAVED'
            value.pop('pending_person', None)
            value.pop('pending_request_id', None)
            return 'SAVED', value, None
        return 'PENDING', value, None
    ref = state.get('reference') or {}
    if (
        ref.get('usage') == 'FOLLOW_UP'
        and ref.get('kind') in ('REQUEST', 'SUBJECT')
        and 'SAVED' in options
    ):
        value = options['SAVED']
        if ref.get('kind') == 'SUBJECT' and ref.get('documents'):
            value = packet(
                value['question'], value['related_questions'], ref['documents'], knowledge, 'SAVED'
            )
        return 'SAVED', value, None
    if 'SAVED' in options:
        # The interpreter did not resolve the reference. Propose the actual
        # active question for explicit readback/approval; never silently send it.
        value = options['SAVED']
        value['needs_question_confirmation'] = True
        return 'SAVED', value, None
    return None, None, 'QUESTION_REQUIRED'


def send_allowed(state):
    """Decide whether this turn authorizes sending rather than merely offering a contact."""
    value = state.get('bound_consultation') or {}
    unresolved = value.get('needs_question_confirmation') and value.get('origin') != 'PENDING'
    return state.get('act') == 'SEND' and not unresolved


def task_key(record):
    """Identity of the substantive task, not the visitor's approval wording."""
    value = record.get('question_context')
    if not value or not value.get('question'):
        return None
    fields = dict(
        person=record['person'],
        question=value['question'],
        documents=sorted(record.get('documents', [])),
        related_questions=value.get('related_questions', []),
        subjects=value.get('subjects', []),
    )
    return hashlib.sha256(
        json.dumps(fields, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()
    ).hexdigest()


def prompt_packet(state, knowledge):
    """Compact contact evidence; do not repeat a question in every H choice.

    Full retrieved passages and immutable question packets remain in execution
    state/logs. Contact selection needs subject expertise, not the missing answer.
    """
    question = state.get('bound_consultation') or {}
    qview = dict(
        question=question.get('question', ''),
        subjects=question.get('subjects', []),
        earlier_visitor_questions=question.get('related_questions', []),
    )
    choices = {
        k: {field: v[field] for field in ('question_id', 'person', 'name', 'document')}
        for k, v in state['handoffs'].items()
    }
    documents = {}
    for row in state['evidence']['sources']:
        if row['document'] not in {v['document'] for v in choices.values()}:
            continue
        d = documents.setdefault(
            row['document'], dict(title=row['title'], contacts=[], authority=[], excerpts=[])
        )
        d['contacts'] = list(dict.fromkeys(d['contacts'] + row['contacts']))
        d['authority'] = list(dict.fromkeys(d['authority'] + row.get('authority', [])))
        text = row.get('text', '')
        if len(d['excerpts']) < 2 and text[:450] not in d['excerpts']:
            d['excerpts'].append(text[:450])
    return dict(
        latest_visitor_message=state['user'],
        requested_recipient=state.get('recipient', 'NONE'),
        resolved_operation='SEND' if send_allowed(state) else 'OFFER',
        send_permitted=send_allowed(state),
        question_confirmation_required=bool(
            question.get('needs_question_confirmation') and question.get('origin') != 'PENDING'
        ),
        question_to_forward=qview,
        supervisor_choices=choices,
        contact_documents=documents,
    )


def render(value, instruction=''):
    """Lossless question + bounded actual context, suitable for staff speech."""
    text = value['question']
    if value.get('subjects'):
        text += '\nSubject: ' + '; '.join(value['subjects'])
    for earlier in value.get('related_questions', []):
        text += '\nEarlier visitor question: ' + earlier
    if instruction and value.get('origin') == 'SAVED' and instruction != value['question']:
        text += '\nVisitor follow-up: ' + instruction
    return text


def search_text(value):
    return render(value)


def attach_choices(knowledge, groups, available):
    sources = []
    choices = {}
    packets = {}
    modes = []
    seconds = 0
    for key in ('PENDING', 'SAVED', 'CURRENT'):
        if key not in groups:
            continue
        value, evidence = groups[key]
        copied = copy.deepcopy(evidence['sources'])
        # A saved, anchored question is about its saved subject. Unrelated hits
        # from the generic word "supervisor" cannot become contact evidence.
        if key in ('SAVED', 'PENDING') and value['documents']:
            copied = [r for r in copied if r['document'] in value['documents']]
        for row in copied:
            row['id'] = 'S' + str(len(sources) + 1)
            sources.append(row)
        for choice in knowledge.handoff_choices(copied).values():
            if key == 'PENDING' and choice['person'] != value.get('pending_person'):
                continue
            choice = copy.deepcopy(choice)
            choice['question_id'] = key
            choice['question'] = value['question']
            choice['subjects'] = value['subjects']
            choices['H' + str(len(choices) + 1)] = choice
        packets[key] = value
        modes.append(evidence['mode'])
        seconds += evidence.get('seconds', 0)
    evidence = dict(
        sources=sources,
        mode=modes[0] if len(set(modes)) == 1 else '+'.join(dict.fromkeys(modes)),
        seconds=round(seconds, 4),
        focus_documents=[],
        question_scoped=True,
    )
    return evidence, knowledge.options(sources, available), choices, packets


CONTACT_PROMPT = '''Select the documented expert for question_to_forward. Return only action.
The controller has already fixed the question and the operation (SEND or OFFER).
Do NOT reinterpret the visitor's permission and do not change the question.
Each allowed action identifies one person and the document linking them to this
subject. Choose the best documented expertise for the question. A relevant
contact can help even when the excerpts omit the requested technical detail.
Honor requested_recipient when supplied. Do not choose a different person because
they are available. If NONE is the only relevant choice, use NONE. Otherwise use
the appropriate allowed action. Do not write an answer or a permission question.'''
