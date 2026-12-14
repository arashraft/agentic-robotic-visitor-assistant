"""Structural attribution. Source IDs establish integrity, not semantic truth.
Incomplete generations can supply completed text parts, never action fields.
"""

import json

KINDS = {'LAB', 'GENERAL', 'INFERENCE', 'UNKNOWN', 'SOCIAL', 'UNVERIFIED'}
LABELS = {
    'GENERAL': 'From general knowledge, not the lab records: ',
    'INFERENCE': 'Tentative inference, not a confirmed lab fact: ',
    'UNKNOWN': 'Not confirmed in the lab records: ',
    'UNVERIFIED': 'I could not verify this answer against the lab records: ',
}


def decode_part(part, ids):
    """One evidence descriptor, rather than contradictory kind/source fields.

    A non-empty list cites records. Otherwise a single literal declares general
    knowledge, inference, uncertainty or social speech. This checks provenance
    structure; it cannot prove that the cited text entails the generated claim.
    """
    if isinstance(part, dict) and set(part) == {'answer', 'evidence'}:
        part = dict(text=part['answer'], evidence=part['evidence'])
    if not isinstance(part, dict) or set(part) != {'evidence', 'text'}:
        raise ValueError('Incomplete evidence/answer part')
    evidence = part['evidence']
    if isinstance(evidence, list):
        if not 1 <= len(evidence) <= 4 or any(not isinstance(i, str) for i in evidence):
            raise ValueError('Lab evidence needs one to four source IDs')
        normalized = dict(kind='LAB', text=part['text'], sources=list(dict.fromkeys(evidence)))
    elif isinstance(evidence, str) and evidence in LABELS.keys() | {'SOCIAL'}:
        normalized = dict(kind=evidence, text=part['text'], sources=[])
    else:
        raise ValueError('Unknown evidence descriptor')
    validate_part(normalized, ids)
    return normalized


def validate_part(part, ids):
    if not isinstance(part, dict) or set(part) != {'kind', 'text', 'sources'}:
        raise ValueError('Incomplete answer part')
    if not isinstance(part['kind'], str) or part['kind'] not in KINDS:
        raise ValueError('Unknown part kind')
    if not isinstance(part['text'], str) or not part['text'].strip() or len(part['text']) > 3000:
        raise ValueError('Invalid part text')
    if not isinstance(part['sources'], list) or any(
        not isinstance(x, str) for x in part['sources']
    ):
        raise ValueError('Invalid source references')
    if set(part['sources']) - ids:
        raise ValueError('Unknown source ID')
    if part['kind'] == 'LAB' and not part['sources']:
        raise ValueError('Lab claim needs a source')
    if part['kind'] in ('GENERAL', 'SOCIAL') and part['sources']:
        raise ValueError('General/social text must not claim lab citations')


def render(parts):
    paragraphs = []
    for p in parts:
        label = LABELS.get(p['kind'], '')
        text = p['text'].strip()
        # Formatting only: do not duplicate a literal provenance prefix the
        # model copied. This does not classify meaning or change any facts.
        while label and text.casefold().startswith(label.strip().casefold()):
            text = text[len(label.strip()) :].lstrip()
        if text:
            paragraphs.append(label + text)
    kinds = {p['kind'] for p in parts}
    if 'LAB' in kinds:
        basis = 'MIXED' if kinds & {'GENERAL', 'INFERENCE', 'UNVERIFIED'} else 'LAB_SUPPORTED'
    else:
        basis = (
            'NON_SUPPORTED' if kinds & {'GENERAL', 'INFERENCE', 'UNKNOWN', 'UNVERIFIED'} else None
        )
    ids = list(dict.fromkeys(x for p in parts for x in p['sources']))
    return '\n\n'.join(paragraphs), basis, ids


def usable_parts(value, ids):
    """Retain readable answers when optional metadata is bad. Never recover actions.

    An invalid citation is labelled UNVERIFIED, not silently called lab evidence
    or general knowledge. Extra fields do not invalidate a useful answer.
    """
    diagnostics = []
    result = []
    if isinstance(value, str):
        text = value.strip()
        if text and not text.startswith(('{', '[', '```')):
            value = [dict(answer=text)]
        else:
            value = []
    if not isinstance(value, list):
        return [], ['INVALID_PARTS_CONTAINER']
    for item in value[:3]:
        if isinstance(item, str):
            item = dict(answer=item)
        if not isinstance(item, dict):
            diagnostics.append('INVALID_PART')
            continue
        text = item.get('answer', item.get('text'))
        if not isinstance(text, str) or not text.strip():
            diagnostics.append('EMPTY_PART')
            continue
        if len(text) > 3000:
            text = text[:3000].rsplit(' ', 1)[0]
            diagnostics.append('PART_LENGTH_LIMIT')
        try:
            part = decode_part(dict(answer=text, evidence=item.get('evidence')), ids)
        except ValueError:
            part = dict(kind='UNVERIFIED', text=text, sources=[])
            diagnostics.append('UNVERIFIED_PART_METADATA')
        result.append(part)
    return result, diagnostics


def recover_usable_parts(raw, ids):
    """Only completed JSON part objects; unfinished text/commands are never guessed."""
    return usable_parts(complete_parts(raw), ids)


def complete_parts(raw):
    """Read whole objects in top-level parts, without repairing partial JSON.

    No guessed closing braces, matching inside quoted strings, or action recovery.
    A malformed/incomplete part ends recovery immediately.
    """
    if not isinstance(raw, str) or len(raw) > 18000:
        return []
    decoder = json.JSONDecoder()
    pos = 0
    length = len(raw)

    def space(i):
        while i < length and raw[i].isspace():
            i += 1
        return i

    pos = space(pos)
    if pos >= length or raw[pos] != '{':
        return []
    pos = space(pos + 1)
    keys = set()
    try:
        while pos < length:
            key, pos = decoder.raw_decode(raw, pos)
            if not isinstance(key, str) or key in keys:
                return []
            keys.add(key)
            pos = space(pos)
            if pos >= length or raw[pos] != ':':
                return []
            pos = space(pos + 1)
            if key == 'parts':
                if pos >= length or raw[pos] != '[':
                    return []
                found = []
                pos = space(pos + 1)
                while pos < length and raw[pos] != ']' and len(found) < 4:
                    try:
                        part, end = decoder.raw_decode(raw, pos)
                    except (ValueError, TypeError):
                        return found
                    if not isinstance(part, dict):
                        return found
                    found.append(part)
                    pos = space(end)
                    if pos >= length or raw[pos] == ']':
                        return found
                    if raw[pos] != ',':
                        return []
                    pos = space(pos + 1)
                return found
            _, pos = decoder.raw_decode(raw, pos)
            pos = space(pos)
            if pos >= length or raw[pos] != ',':
                return []
            pos = space(pos + 1)
    except (ValueError, TypeError):
        return []
    return []


def recover_parts(raw, ids):
    valid = []
    for part in complete_parts(raw):
        try:
            part = decode_part(part, ids)
        except ValueError:
            break
        valid.append(part)
    return valid


def completed_header_value(raw, wanted):
    """Read a completed top-level scalar before an unfinished parts array.

    Never repair JSON or search inside quoted strings/nested objects. This is
    used only for a declared MISSING answer, never for actions or consent.
    """
    if not isinstance(raw, str) or len(raw) > 18000:
        return None
    decoder = json.JSONDecoder()
    text = raw.lstrip()
    if not text.startswith('{'):
        return None
    pos = 1
    keys = set()

    def space(i):
        while i < len(text) and text[i].isspace():
            i += 1
        return i

    try:
        while pos < len(text):
            key, pos = decoder.raw_decode(text, space(pos))
            if not isinstance(key, str) or key in keys:
                return None
            keys.add(key)
            pos = space(pos)
            if pos >= len(text) or text[pos] != ':':
                return None
            value, pos = decoder.raw_decode(text, space(pos + 1))
            if key == wanted:
                return value if isinstance(value, str) else None
            pos = space(pos)
            if pos >= len(text) or text[pos] != ',':
                return None
            pos += 1
    except (ValueError, TypeError):
        pass
    return None
