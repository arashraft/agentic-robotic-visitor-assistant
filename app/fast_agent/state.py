"""Delivered dialogue and consultation records; no generated topic summaries."""

import copy
import json
import os
import uuid


def new_session(name, available):
    """Create empty visitor state; availability is supplied by the operator/physical roster."""
    return dict(
        id=uuid.uuid4().hex,
        name=name,
        available=list(available),
        history=[],
        context=None,
        pending=None,
        requests=[],
        ended=False,
        ended_by=None,
        declined=[],
        epoch=0,
    )


def save(path, session):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(session, ensure_ascii=False, indent=2))
    os.replace(temporary, path)


def reset_topic(session):
    """Clear conversational references and expire offers without deleting submitted requests."""
    out = copy.deepcopy(session)
    out.update(history=[], context=None, pending=None, epoch=out['epoch'] + 1)
    for r in out['requests']:
        if r['status'] == 'OFFERED':
            r['status'] = 'EXPIRED'
    return out


def depart(session):
    """End the visit and clear context that must not carry into the next visitor."""
    out = reset_topic(session)
    out['ended'] = True
    out['ended_by'] = 'OPERATOR'
    return out


def reply(session, rid, text, people):
    out = copy.deepcopy(session)
    r = next((r for r in out['requests'] if r['id'] == rid), None)
    if not r or r['status'] != 'SUBMITTED':
        raise ValueError('No submitted request with that ID in this session')
    r['reply'] = text
    r['status'] = 'RECEIVED' if out['ended'] else 'DELIVERED'
    message = 'Simulated reply from ' + people[r['person']]['name'] + ': ' + text
    if not out['ended']:
        out['history'].append(dict(user='[supervisor reply]', assistant=message, passages=[]))
        out['history'] = out['history'][-4:]
        # A reply is attributed to this simulation, never promoted to lab KB.
        # Do not cancel a different offer the visitor is currently considering.
        out['context'] = dict(
            user=r['question'],
            query=r['question'],
            request_text=r['question'],
            related_requests=[],
            request_documents=r.get('documents', []),
            assistant=message,
            passages=[],
            documents=r.get('documents', []),
            source='SIMULATED_SUPERVISOR_REPLY',
            request_id=r['id'],
        )
    return out, message
