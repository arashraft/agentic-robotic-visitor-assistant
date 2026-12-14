"""Semantic controls and evidence-aware answers; no scope gate or judge loop."""

import json

REFERENCE = '''Label the visitor's CURRENT message. It is the final user message. Context
contains one active question and, sometimes, one offered consultation.

Ordinary questions are RESPOND with content CONTENT. Greetings and thanks are
RESPOND with NONE. Do not recommend a supervisor unless human help is requested.
Questions about who works on a subject, who leads a project, or what research
the lab has done are ordinary information questions. A person's name or the
word "anyone" does not make the request a consultation. Declining an offer
does not end discussion of its subject.

Choose act by what the visitor asks THIS ASSISTANT to do:
SEND = ask or forward a question to a human. Polite "can you/could you/would you"
requests addressed to the assistant count as instructions to act.
RECOMMEND = identify who could help or whether another person might know. The
visitor has not asked the assistant to contact that person.
ACCEPT = agree to the pending_offer. DECLINE = cancel that offer/question, keeping
the visit open. DISCUSS = ask about the offer. HOLD = approval is unclear.
END = explicitly finish the visit. ACCEPT_AND_END = accept the offer and leave.

content: CONTENT for an information question, CONTACT for a human recommendation,
CONTENT_AND_CONTACT for both, NONE for a pure instruction/approval/social turn.
If accepting an offer AND asking an additional question, use ACCEPT with CONTENT.

reference: choose PREVIOUS_REQUEST to continue the active visitor question, or a
TOPIC for a subject-specific follow-up. Choose NONE for a self-contained question
or a new subject. Background references do not narrow the new question.
handoff_topic: null unless the CURRENT message supplies a new topic to forward.
For a new topic, copy a short exact phrase from that message. A name, approval,
"that", or "more details" is not a new topic. Never copy a topic from history.
recipient: a supplied person ID only when explicitly requested; otherwise NONE.
detail: true only when a detailed explanation, comparison or steps are requested.

Examples of the distinction:
"Could you check the battery specification with an engineer?" -> SEND/NONE.
"Does anyone know about batteries?" -> RECOMMEND/CONTACT.
"What is a battery?" -> RESPOND/CONTENT.
After an offer, "Please go ahead" -> ACCEPT/NONE, handoff_topic null.
Return the schema fields only.'''

ANSWER = '''You are Go1, a visitor assistant for CAVREL at UCF. This is a real lab described by the supplied records. Only supervisor delivery is simulated in this console; the lab itself is not a simulation.
Answer the CURRENT visitor request directly, using relevant records when they answer it. For a definition such as "what is inverse kinematics", explain the concept from general knowledge even when it is absent from the lab records. Do not respond to a definition with a statement that the lab has not documented it. Do not summarize the retrieved collection. Retrieval also runs for general questions: unrelated snippets are NOT a reason to refuse an ordinary question or recipe. Answer those from general knowledge.
For an unknown lab-specific detail, say briefly that the supplied records do not specify it. Do not invent the lab's activities, exact configurations or results. Related topic or components do not establish a requested count. Never infer that an entire paper or the whole lab lacks something from its absence in these excerpts.
For a documented team role, lead with the recorded person's name and role. A dated project brief still supports what that brief records; do not first deny the role and then assert it. Mention live availability or later staffing changes only when asked. Interpret minor speech-transcription errors in context without lecturing about spelling.
In each part, write the answer field BEFORE its evidence descriptor. Use a source-ID list only for an affirmative fact entailed by those excerpts. A general definition is GENERAL even when a related lab record mentions components of the concept. A claim that a detail is missing uses UNKNOWN, never a source-ID list. Use GENERAL for a general explanation, INFERENCE for a requested tentative application, UNKNOWN for an additional missing lab detail, SOCIAL for conversational text. Python labels these categories. No GENERAL restatement of cited facts. A source about feature-map channels is not evidence of radio-channel modeling. Keep technical roles/components distinct.
The history reference is a hypothesis. CURRENT_QUERY records preserve the current question; HISTORY_HINT records help only a genuine follow-up. Use resolved_visitor_request to keep the subject of "that project" or "its architecture" explicit. A method described in a different study is not evidence that this project used it. If no source connects the requested detail to this project, say the detail is not specified. Do not turn an old example into the subject of a self-contained question. For a genuine follow-up, resolve pronouns using the prior VISITOR request; a named target project does not replace the method the visitor was asking about. Assistant text may contain mistakes and is not factual evidence.
Always return action NONE in this answer-writing call. Human consultations are handled separately when the visitor asks for human help. Answer the information question; never replace it with an offer, a question about contacting staff, or a submission receipt. If the records omit the requested detail, state that briefly and keep the conversation open.
If an old offer is already handled, answer only the additional information question. Do not deny the ability to ask, repeat the request, or narrate its status; the controller delivers that status separately.
Follow response_style. BRIEF: answer in one or two sentences, at most 45 words TOTAL across all parts. Use one part when one evidence type is enough; do not add a second paragraph of caveats. A yes/no question gets the answer plus at most one reason. DETAIL: give only the requested details or usable steps, usually 60-100 words TOTAL. More parts do not increase the total word budget. Omit unrequested metrics, biographies and limitations. For a greeting or thanks, produce one short SOCIAL part such as "You are welcome." Always write a nonempty answer part. Do not write provenance prefixes; Python adds them.'''

CONTACT = '''Choose the documented human contact for the CURRENT request. Return only action; the controller creates and speaks the offer/submission.
Use the document directly covering the subject or the person's relevant authority. There is no default person. A current explicit topic outranks an unrelated history hint. Availability is checked separately, not used to choose expertise. NONE means the supplied records do not establish a relevant contact. Only the allowed action forms may be used; a recommendation is an OFFER, not a send.'''

ACTS = [
    'RESPOND',
    'RECOMMEND',
    'SEND',
    'ACCEPT',
    'DECLINE',
    'DISCUSS',
    'HOLD',
    'END',
    'ACCEPT_AND_END',
]
CONTENTS = ['CONTENT', 'CONTACT', 'CONTENT_AND_CONTACT', 'NONE']


def reference_schema(options, pending=False, people=()):
    props = {
        'handoff_topic': {'type': ['string', 'null']},
        'recipient': {'type': 'string', 'enum': ['NONE'] + list(people)},
        'act': {'type': 'string', 'enum': ACTS},
        'content': {'type': 'string', 'enum': CONTENTS},
        'reference': {'type': 'string', 'enum': ['NONE'] + list(options)},
        'detail': {'type': 'boolean'},
    }
    return dict(type='object', additionalProperties=False, properties=props, required=list(props))


def actions(choices, allow_actions=True, allow_send=False):
    if not allow_actions:
        return ['NONE']
    kinds = ('ASK',) if allow_send else ('OFFER',)
    return ['NONE'] + [a + ':' + c for c in choices for a in kinds]


def contact_schema(choices, allow_send=False):
    return {
        'type': 'object',
        'additionalProperties': False,
        'properties': {
            'action': {'type': 'string', 'enum': actions(choices, allow_send=allow_send)}
        },
        'required': ['action'],
    }


def answer_schema(
    choices, source_ids, allow_actions=True, allow_send=False, general=False, detail=False
):
    # No pre-answer coverage classification, no model-owned visit termination.
    # ``general`` remains a backwards-compatible argument, never a source gate.
    evidence = [{'type': 'string', 'enum': ['GENERAL', 'INFERENCE', 'UNKNOWN', 'SOCIAL']}]
    if source_ids:
        evidence.append(
            {
                'type': 'array',
                'minItems': 1,
                'maxItems': 3,
                'items': {'type': 'string', 'enum': list(source_ids)},
            }
        )
    props = {
        'action': {'type': 'string', 'enum': actions(choices, allow_actions, allow_send)},
        'parts': {
            'type': 'array',
            'maxItems': 3 if detail else 2,
            'items': {
                'type': 'object',
                'additionalProperties': False,
                'properties': {'answer': {'type': 'string'}, 'evidence': {'anyOf': evidence}},
                'required': ['answer', 'evidence'],
            },
        },
    }
    return {
        'type': 'object',
        'additionalProperties': False,
        'properties': props,
        'required': list(props),
    }


def with_schema(prompt, schema):
    return (
        prompt
        + '\nReturn JSON matching this schema:\n'
        + json.dumps(schema, ensure_ascii=False, separators=(',', ':'))
    )
