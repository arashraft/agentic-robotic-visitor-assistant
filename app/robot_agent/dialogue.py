"""Dialogue graph; physical delivery changes only the transport wording."""

import copy
from audio_agent.dialogue import AudioEngine


class RobotModel:
    def __init__(self, model):
        self.model = model

    def __getattr__(self, name):
        return getattr(self.model, name)

    async def generate(self, messages, schema, seconds, tokens=320, stage='answer'):
        if stage == 'answer':
            messages = copy.deepcopy(messages)
            old = 'Only supervisor delivery is simulated in this console; the lab itself is not a simulation.'
            new = (
                'This is a spoken conversation on the lab robot. After the visitor authorizes a '
                'consultation, a separate controller searches for the enrolled supervisor, asks the '
                'saved question and obtains a confirmed human reply before returning to the original '
                'visitor. Never claim a trip or delivery has already succeeded. Use concise natural speech.'
            )
            messages[0]['content'] = messages[0]['content'].replace(old, new)
        return await self.model.generate(messages, schema, seconds, tokens, stage)


class RobotEngine(AudioEngine):
    @staticmethod
    def submit(record, session, user, messages):
        if record['person'] not in session['available']:
            record['status'] = 'UNAVAILABLE'
            messages.append(record['name'] + ' is unavailable, so I have not sent the question.')
            return None
        record.update(
            status='SUBMITTED',
            consent_text=user,
            transport='PHYSICAL_ROBOT',
            delivery_status='QUEUED_FOR_SUPERVISOR',
        )
        messages.append(
            'I will look for ' + record['name'] + ', ask your question, and bring you their reply.'
        )
        return dict(id=record['id'], person=record['person'], status='QUEUED_FOR_SUPERVISOR')
