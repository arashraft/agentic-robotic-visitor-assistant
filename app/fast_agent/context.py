"""Bind context IDs to source-owned text; never rewrite a visitor's question."""

import copy


def choices(session, knowledge):
    previous = session.get('context')
    if not previous:
        return {}
    result = {}
    request = previous.get('request_text', previous['user'])
    for row in knowledge.topic_names(previous.get('documents', [])):
        # An organization-wide overview is background, not one project/topic.
        # The previous request remains available separately, without narrowing
        # it to every example mentioned by that overview.
        if row.get('kind') == 'organization':
            continue
        number = 1 + sum(r['kind'] == 'SUBJECT' for r in result.values())
        key = 'TOPIC_' + str(number)
        result[key] = dict(
            kind='SUBJECT',
            usage='FOLLOW_UP',
            documents=[row['document']],
            titles=[row['title']],
            aliases=row.get('aliases', []),
            visitor_request=request,
            related_requests=list(previous.get('related_requests', []))[:1],
        )
        result['BACKGROUND_' + key] = dict(
            result[key],
            kind='BACKGROUND',
            usage='BACKGROUND',
            visitor_request='',
            related_requests=[],
        )
    if request:
        # Answer examples are possible subjects, not the scope of the request.
        # An overview mentioning CAA-GMM must not constrain the next broad lab
        # question to CAA-GMM when the model selects PREVIOUS_REQUEST.
        docs = list(previous.get('request_documents', previous.get('documents', [])))[:3]
        docs = [
            r['document'] for r in knowledge.topic_names(docs) if r.get('kind') != 'organization'
        ]
        result['PREVIOUS_REQUEST'] = dict(
            kind='REQUEST',
            usage='FOLLOW_UP',
            documents=docs,
            titles=[r['title'] for r in knowledge.topic_names(docs)],
            visitor_request=request,
            related_requests=list(previous.get('related_requests', []))[:1],
        )
        result['BACKGROUND_PREVIOUS_REQUEST'] = dict(
            result['PREVIOUS_REQUEST'], kind='BACKGROUND', usage='BACKGROUND'
        )
    return result


def bind(user, selected, options):
    if selected == 'NONE':
        return dict(
            query=user,
            reference_id='NONE',
            reference=None,
            request_text=user,
            related_requests=[],
            referenced_documents=[],
            reference_scope='NONE',
            input_preserved=True,
        )
    if selected not in options:
        raise ValueError('Unknown context reference ID')
    ref = copy.deepcopy(options[selected])
    query = user
    if ref['titles']:
        query += '\nReferenced subject: ' + '; '.join(ref['titles'])
    related = list(
        dict.fromkeys(
            x for x in [ref['visitor_request']] + ref.get('related_requests', []) if x and x != user
        )
    )[:2]
    for request in related:
        query += '\nReferenced visitor request: ' + request
    return dict(
        query=query,
        reference_id=selected,
        reference=ref,
        request_text=user,
        related_requests=related,
        referenced_documents=ref['documents'] if ref.get('usage') != 'BACKGROUND' else [],
        reference_scope=ref.get('usage', 'FOLLOW_UP'),
        input_preserved=True,
    )


def request_question(state, evidence):
    question = state['request_text']
    for request in state.get('related_requests', []):
        question += '\nReferenced visitor request: ' + request
    titles = list(dict.fromkeys(r['title'] for r in evidence))
    if titles:
        question += '\nSubject: ' + '; '.join(titles)
    return question
