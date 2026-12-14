"""Small, auditable control grammar around the fallible turn interpreter.

This does not answer questions or assign expertise. It recognizes explicit
English control clauses, binds pronouns to stored tasks, and keeps additional
questions separate. Unrecognized wording still uses the semantic interpreter;
it cannot authorize a new send or end the visit without explicit wording.
Names come from contacts.yaml, never from a hard-coded project/test list.
"""

import re


def clean(text):
    return re.sub(r"\s+", " ", text.replace("’", "'")).strip(" \t\n.,;?!")


def person_pattern(people):
    names = set()
    for ident, person in people.items():
        names.update([ident, person['name'], *person.get('aliases', [])])
    return r"(?:" + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)) + r")"


def recipient(text, people):
    # Only the recipient position of a control clause is inspected. A name in
    # the question (e.g. 'ask Fallah about Arash's paper') is not a recipient.
    found = []
    for ident, person in people.items():
        names = [ident, person['name'], *person.get('aliases', [])]
        if any(re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", text, re.I) for n in names):
            found.append(ident)
    return found[0] if len(found) == 1 else ('AMBIGUOUS' if found else 'NONE')


def referring(text):
    """A demonstrative/detail refinement needs an existing substantive task."""
    value = clean(text).lower()
    return bool(
        re.match(r"^(?:that|this|it|its|those|these|the same|the previous|the earlier)\b", value)
        or re.fullmatch(
            r"(?:some |a few )?(?:more |further |additional )?(?:details?|information|explanation)(?: please)?",
            value,
        )
        or re.fullmatch(r"(?:the |my )?(?:question|answer|topic)(?: please)?", value)
    )


def strip_lead(text):
    return re.sub(
        r"^(?:(?:so|well|actually|instead|yes|yeah|okay|ok|sure|please)\b[ ,;]*)+",
        "",
        text,
        flags=re.I,
    )


def availability_question(text):
    return bool(
        re.fullmatch(
            r"(?:who(?: is|'s)\s+(?:(?:currently|now)\s+)?available(?:\s+(?:as|to be)\s+(?:a |the )?supervisor)?(?:\s+(?:now|today))?|which supervisors? (?:is|are) (?:currently )?available(?: now| today)?)",
            clean(text),
            re.I,
        )
    )


def needs_context(text):
    return bool(re.search(r"\b(?:it|its|that|those|these|their)\b", text, re.I))


def clauses(text):
    # Do not split initials, abbreviations or the body of a question at 'and'.
    # Split only a sentence/coordination followed by a new control/question verb.
    start = r"(?:also[, ]+)?(?:please\s+)?(?:ask\b|check\b|take\b|send\b|forward\b|explain\b|describe\b|give me\b|tell me\b|what\b|how\b|why\b|can you\b|could you\b|would you\b|do not\b|don't\b|goodbye\b|bye\b|I am (?:leaving|done)\b|I'm (?:leaving|done)\b)"
    return [
        clean(x)
        for x in re.split(
            r"(?:[.;?!]\s+|,?\s+and\s+|,\s*(?:then\s+)?)(?=" + start + r")", text, flags=re.I
        )
        if clean(x)
    ]


def analyze(text, people):
    """Return a complete control interpretation, or None for ordinary language."""
    original = clean(text)
    value = re.sub(r"^also[, ]+", "", original, flags=re.I)
    name = person_pattern(people)
    human = r"(?:(?:dr\.?|professor|prof\.?)\s+)?" + name
    generic = r"(?:(?:a |the |my |our )?(?:relevant |appropriate )?(?:supervisor|engineer|expert|staff member|person)|someone|somebody|anyone|anybody|him|her|them)"
    target = r"(?:" + human + "|" + generic + ")"
    # Canceling a question never implies ending a visit.
    cancel = re.fullmatch(
        r"(?:no(?: thanks| thank you)?|(?:no(?: thanks| thank you)?[, ]+)?(?:never\s*mind(?:[, ]+(?:forget|cancel|leave)\b.*)?|forget\s+(?:that|this|it|the|my)\b.*|cancel\s+(?:that|this|it|the|my)\b.*|(?:please\s+)?(?:do not|don't)\s+(?:ask|send|forward|contact|check|take)\b.*|leave\s+(?:it|(?:that|this|the)\s+(?:question|request|topic))\b.*))",
        value,
        re.I,
    )
    if cancel:
        return dict(act='DECLINE', topic='', recipient='NONE', text=original)
    if re.fullmatch(
        r"(?:goodbye|bye(?: bye)?|(?:thanks[, ]+)?(?:I am|I'm) (?:leaving(?: now)?|done for (?:today|now))|(?:that's|that is) all(?: for (?:now|today))?(?: thanks)?|end (?:the |this )?(?:visit|conversation))",
        value,
        re.I,
    ) or re.search(r"\bI (?:will|am going to) (?:leave|head out|go now)\b", value, re.I):
        return dict(act='END', topic='', recipient='NONE', text=original)
    if re.fullmatch(
        r"(?:yes|yeah|yep|sure|ok(?:ay)?)(?:[, ]+(?:please|go ahead(?: then)?|do it(?: then)?|that is the question))?|(?:please )?(?:go ahead|do(?: it| that)?|proceed)(?: then)?|that would help|sounds good|of course|that's fine",
        value,
        re.I,
    ):
        return dict(act='ACCEPT', topic='', recipient='NONE', text=original)

    value = strip_lead(value)
    # Explicitly address the assistant or use an imperative. Conditional,
    # hypothetical, reported and quoted instructions do not match this grammar.
    value = re.sub(
        r"^(?:would you mind\s+|(?:can|could|would|will) you(?: please)?\s+|I (?:want|need|would like) you to\s+)",
        "",
        value,
        flags=re.I,
    )
    value = re.sub(r"^please\s+", "", value, flags=re.I)
    value = re.sub(r"^try\s+", "", value, flags=re.I)
    directive = re.match(
        r"^(ask(?:ing)?|check(?:ing)? with|consult(?:ing)?|contact(?:ing)?|(?:take|taking|send|sending|forward|forwarding|relay|relaying))\b\s*(.*)$",
        value,
        re.I,
    )
    if directive:
        verb, rest = directive.groups()
        if any(mark in original for mark in ('"', '\u201c', '\u201d')):
            return dict(act='HOLD', topic='', recipient='NONE', text=original)
        if re.search(r"\b(?:unless|only if|after|once)\b", rest, re.I):
            return dict(act='HOLD', topic='', recipient='NONE', text=original)
        if verb.lower().startswith(('take', 'taking', 'send', 'forward', 'relay')):
            match = re.fullmatch(
                r"(.+?)\s+to\s+(" + target + r")(?:\s+(?:for me|please|instead|then))*", rest, re.I
            )
            if not match:
                return dict(
                    act='SEND' if referring(rest) else 'HOLD',
                    topic='',
                    recipient='NONE',
                    text=original,
                )
            body, address = match.groups()
        else:
            match = re.match(r"^(" + target + r")(?!\w)\s*(.*)$", rest, re.I)
            if match:
                address, body = match.groups()
                # Additional person names in a recipient list require a choice.
                if re.match(r"^(?:or|and)\s+" + target, body, re.I):
                    return dict(act='HOLD', topic='', recipient='NONE', text=original)
            else:
                # 'ask that question from a supervisor' and 'ask about X'.
                match = re.match(
                    r"^(.*?)\s+(?:from|of)\s+(" + target + r")(?:\s+please)?$", rest, re.I
                )
                body, address = match.groups() if match else (rest, '')
        who = recipient(address, people)
        body = re.sub(r"^(?:about|regarding)\s+", "", body, flags=re.I)
        body = re.sub(r"\s*(?:\b(?:instead|then|please|again)|\bfor me)\s*$", "", body, flags=re.I)
        body = clean(body)
        if re.fullmatch(
            r"(?:something else|(?:a |the )?(?:different|another|new) (?:question|topic))",
            body,
            re.I,
        ):
            return dict(act='HOLD', topic='', recipient='NONE', text=original)
        # A bare unknown recipient must not become a new question.
        if (
            not address
            and body
            and not re.match(r"^(?:whether|if|what|why|how|when|where|who|which)\b", body, re.I)
            and not referring(body)
            and not rest.lower().startswith(('about ', 'regarding '))
        ):
            return dict(act='HOLD', topic='', recipient='NONE', text=original)
        if re.search(r"\bif\b", body, re.I) and not re.match(r"^(?:if|whether)\b", body, re.I):
            return dict(act='HOLD', topic='', recipient='NONE', text=original)
        return dict(
            act='SEND' if who != 'AMBIGUOUS' else 'HOLD',
            topic='' if referring(body) else body,
            recipient=who if who != 'AMBIGUOUS' else 'NONE',
            text=original,
        )

    recommendation = (
        re.match(
            r"^(?:who|whom)\b.*\b(?:help|knows?|answer|explain|confirm|ask|contact|check)\b",
            original,
            re.I,
        )
        or re.search(
            r"\b(?:who|whom)\s+(?:should|could|can|would)\s+(?:I|we)\s+(?:ask|contact|consult|check with|talk to|speak to)\b",
            original,
            re.I,
        )
        or re.match(
            r"^(?:is there|does)\s+(?:anyone|someone|anybody|somebody)\s+(?:who\s+)?(?:(?:can|could|would|might)\s+)?(?:knows?|answer|explain|help|confirm)\b",
            original,
            re.I,
        )
        or re.match(
            r"^(?:can|could|would|might|does)\s+("
            + target
            + r")\s+(?:help|know|answer|explain|be able)\b",
            original,
            re.I,
        )
    )
    if recommendation:
        boundary = re.split(
            r"\b(?:help|know|answer|explain|about|regarding)\b", original, maxsplit=1, flags=re.I
        )[0]
        match = re.search(r"\b(?:about|regarding|with)\s+(.+)$", original, re.I)
        if not match:
            match = re.search(r"\b(?:explain|answer|know|confirm)\s+(.+)$", original, re.I)
        body = clean(match.group(1)) if match else ''
        body = re.split(r",\s*(?:who|whom)\b", body, maxsplit=1, flags=re.I)[0]
        who = recipient(boundary, people)
        return dict(
            act='RECOMMEND',
            topic='' if referring(body) else body,
            recipient=who if who != 'AMBIGUOUS' else 'NONE',
            text=original,
        )
    return None


def normalize(raw, user, session, knowledge, refs):
    """Constrain model controls using visitor words and existing task state."""
    out = dict(raw)
    parts = clauses(user)
    interpreted = [(text, analyze(text, knowledge.people)) for text in parts]
    controls = [value for _, value in interpreted if value]
    additions = [text for text, value in interpreted if not value]
    # A visitor may state a new question before asking us to take it to a
    # supervisor. Bind those current words, rather than rejecting the preamble
    # or forwarding an unrelated older question.
    introduction = (
        re.fullmatch(r"I (?:want|would like|need) to know\s+(?:about\s+)?(.+)", parts[0], re.I)
        if len(parts) == 2
        else None
    )
    if (
        introduction
        and interpreted[0][1] is None
        and len(controls) == 1
        and controls[0]['act'] == 'SEND'
        and not controls[0]['topic']
        and not referring(introduction.group(1))
        and not re.search(r"\b(?:only if|unless|after|once|before)\b", parts[0], re.I)
    ):
        chosen = controls[0]
        return dict(
            out,
            act='SEND',
            content='NONE',
            handoff_topic=parts[0],
            handoff_text=parts[0],
            recipient=chosen['recipient'],
            reference='NONE',
            additional_question='',
            control_source='EXPLICIT_CURRENT_QUESTION_AND_SEND',
        )
    # A comma must never turn a condition/report into an imperative. "If I
    # agree later, ask ..." is not authorization to send now.
    if any(v['act'] in ('SEND', 'ACCEPT') for v in controls) and re.match(
        r"^(?:if|unless|when|after|once|before|assuming)\b", clean(user), re.I
    ):
        return dict(
            out,
            act='HOLD',
            content='NONE',
            handoff_topic=None,
            recipient='NONE',
            reference='NONE',
            control_source='CONDITIONAL_CONTROL',
            additional_question='',
        )
    if any(v['act'] == 'SEND' for v in controls):
        for text, value in interpreted:
            if value:
                break
            if not re.match(
                r"^(?:what|how|why|which|can you|could you|explain|describe|give me|tell me)\b",
                text,
                re.I,
            ) and not re.fullmatch(
                r"(?:so|well|actually|instead|also)|I (?:want|would like|need) to know (?:more|further|additional) details",
                text,
                re.I,
            ):
                return dict(
                    out,
                    act='HOLD',
                    content='NONE',
                    handoff_topic=None,
                    recipient='NONE',
                    reference='NONE',
                    control_source='QUALIFIED_CONTROL',
                    additional_question='',
                )
    # 'more details' refines the existing question when accompanied by a send.
    additions = [
        re.sub(r"^also[, ]+", "", x, flags=re.I)
        for x in additions
        if not re.fullmatch(
            r"(?:so|well|actually|instead|also)|I (?:want|would like|need) to know (?:more|further|additional) details",
            x,
            re.I,
        )
    ]
    operations = [v for v in controls if v['act'] not in ('ACCEPT',)]
    if operations and len({(v['act'], v['recipient'], v['topic']) for v in operations}) == 1:
        operations = operations[-1:]
    if operations and any(v['act'] == 'END' for v in operations):
        others = [v for v in operations if v['act'] != 'END']
        if all(v['act'] in ('DECLINE',) for v in others):
            operations = [next(v for v in operations if v['act'] == 'END')]
        elif (
            len(others) == 1
            and others[0]['act'] == 'SEND'
            and not others[0]['topic']
            and session.get('pending')
        ):
            operations = [dict(others[0], act='ACCEPT_AND_END')]
    if len(operations) > 1:
        out.update(
            act='HOLD',
            content='CONTENT' if additions else 'NONE',
            handoff_topic=None,
            recipient='NONE',
        )
        out['control_source'] = 'AMBIGUOUS_MULTIPLE_CONTROLS'
    elif controls:
        chosen = (operations or controls)[-1]
        act = chosen['act']
        if act == 'END' and any(v['act'] == 'ACCEPT' for v in controls):
            act = 'ACCEPT_AND_END'
        out.update(
            act=act,
            handoff_topic=chosen['topic'],
            recipient=chosen['recipient'],
            content='CONTENT' if additions else ('CONTACT' if act == 'RECOMMEND' else 'NONE'),
        )
        out['handoff_text'] = user if len(parts) == 1 else chosen['text']
        out['additional_question'] = '. '.join(additions)
        out['control_source'] = 'EXPLICIT_CONTROL_CLAUSE'
        if chosen['topic']:
            out['reference'] = 'NONE'
        elif act in ('SEND', 'RECOMMEND', 'ACCEPT') and 'PREVIOUS_REQUEST' in refs:
            out['reference'] = 'PREVIOUS_REQUEST'
    else:
        # The interpreter cannot divert an ordinary question into CONTACT.
        # People, authors and team roles are factual subjects, not instructions
        # to contact those people. Human operations require a control clause.
        information = bool(
            re.match(
                r"^(?:who|whom|whose|what|which|when|where|why|how|do|does|did|is|are|was|were|has|have|had|can|could|would|will|tell me|explain|describe)\b",
                clean(user),
                re.I,
            )
        )
        misplaced_contact = out.get('act') in ('SEND', 'RECOMMEND') or out.get('content') in (
            'CONTACT',
            'CONTENT_AND_CONTACT',
        )
        if information or misplaced_contact:
            out.update(act='RESPOND', content='CONTENT', handoff_topic=None, recipient='NONE')
            # Correct the operation without discarding a valid subject hint.
            # Self-contained questions still start fresh.
            if misplaced_contact and (not needs_context(user) or knowledge.entities(user)):
                out['reference'] = 'NONE'
            if re.match(
                r"^(?:who|whom|whose|do|does|did|is|are|was|were|has|have|had)\b", clean(user), re.I
            ):
                out['detail'] = bool(
                    re.search(
                        r"\b(?:in detail|detailed|compare|comparison|step.by.step)\b", user, re.I
                    )
                )
        elif out.get('act') == 'ACCEPT_AND_END':
            out.update(act='HOLD', content='NONE')
        elif out.get('act') == 'ACCEPT':
            out['act'] = 'HOLD'
        elif out.get('act') == 'END' and not re.match(r"^Before I (?:go|leave)\b", user, re.I):
            out.update(act='RESPOND', content='CONTENT')
        if out.get('act') in ('SEND', 'RECOMMEND', 'ACCEPT'):
            topic = out.get('handoff_topic')
            if isinstance(topic, str) and (
                referring(topic) or recipient(topic, knowledge.people) != 'NONE'
            ):
                out['handoff_topic'] = None
        out['control_source'] = 'SEMANTIC_INTERPRETER'

    # A short anaphoric follow-up must retain the active subject when the model
    # returns NONE. Explicit new subjects and background/comparison choices win.
    if (
        out.get('reference') == 'NONE'
        and out.get('act') == 'RESPOND'
        and 'PREVIOUS_REQUEST' in refs
        and not knowledge.entities(user)
        and needs_context(user)
        and re.match(
            r"^(?:who|whom|whose|how|what|why|which|do|does|did|is|are|was|were|has|have|had|can|could|would|will)\b",
            strip_lead(clean(user)),
            re.I,
        )
    ):
        out['reference'] = 'PREVIOUS_REQUEST'
    return out
