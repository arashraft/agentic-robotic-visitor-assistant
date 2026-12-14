"""Responsive terminal operator controls around a single half-duplex audio job."""

import asyncio
import contextlib
import copy
import json
import signal
import time
from .dialogue import classify_confirmation


COMMANDS = '''Commands (type then Enter, even while listening):
  /staff arash | /staff fallah   identify the requested supervisor at the mic
  /visitor                      identify the returning visitor; speak the saved reply
  /confirm                      approve the displayed supervisor readback
  /redo                         record the supervisor answer again
  /pause | /retry                pause, or resume saved audio/listening
  /repeat                       repeat the last fully played output
  /cancel-handoff                cancel this consultation
  /new [name]                   start a different visitor (old session stays saved)
  /depart | /end                 close this visit; no motion
  /status | /quit
Silence does not end a visit. Say goodbye to finish conversationally.
Operator role selection identifies who is at the shared mic; it is not biometric verification.'''


class AudioApp:
    def __init__(self, controller, engine, audio, console, sessions, log, args):
        self.c = controller
        self.engine = engine
        self.audio = audio
        self.console = console
        self.sessions = sessions
        self.log = log
        self.args = args
        self.job = None
        self.kind = None
        self.meta = None
        self.need_health = False
        self.next_at = 0.0
        self.last_health = None
        self.last_spoken = None
        self.shown_phase = None
        self.quitting = False
        self.started = 0.0
        self.notice = 0.0

    def persist(self):
        try:
            self.c.save(self.sessions)
        except (OSError, ValueError) as exc:
            print('SESSION_SAVE_WARNING:', str(exc), '; continuing in memory.', flush=True)
            self.log('session_save_warning', error=str(exc))

    def status(self):
        print('AUDIO_STATE', json.dumps(self.c.status(), ensure_ascii=False), flush=True)

    def show_phase(self):
        phase = (self.c.phase, bool(self.c.outbox), self.c.data['paused'], self.audio.warm)
        if phase == self.shown_phase:
            return
        self.shown_phase = phase
        self.status()
        if self.c.phase == 'WAIT_SUPERVISOR' and not self.c.outbox:
            r = self.c.request()
            print('SUPERVISOR_NEEDED:', r['name'], '|', r['question'], flush=True)
            print(
                'Bring that supervisor to the microphone, then type /staff ' + r['person'],
                flush=True,
            )
        elif self.c.phase == 'WAIT_VISITOR' and not self.c.outbox:
            print(
                'RETURN_TO_VISITOR: bring the visitor to the mic, then type /visitor.', flush=True
            )
        elif self.c.phase == 'WAIT_NEW':
            print(
                'SEARCH_READY: stationary test; no movement. Type /new for another visitor.',
                flush=True,
            )

    def launch(self, kind, coroutine, meta=None):
        if self.job is not None:
            raise RuntimeError('Audio operation overlap')
        self.kind = kind
        self.meta = meta
        self.started = time.monotonic()
        self.notice = self.started + 5
        self.job = asyncio.create_task(coroutine)

    async def stop_job(self):
        if not self.job:
            return
        job = self.job
        self.job = None
        job.cancel()
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await job
        self.log('operation_canceled', kind=self.kind, retained_outbox=bool(self.c.outbox))
        self.kind = None
        self.meta = None

    def schedule(self):
        if self.job or self.c.data['paused'] or time.monotonic() < self.next_at:
            return
        if not self.audio.warm:
            print('WARMING_EXISTING_WHISPER_AND_PIPER', flush=True)
            self.launch(
                'warm',
                self.audio.request(
                    'warm',
                    180,
                    wait_seconds=self.args.speech_wait,
                    threshold=self.args.mic_threshold,
                    end_silence=self.args.end_silence,
                ),
            )
            return
        if self.need_health:
            self.launch('health', self.audio.request('health', 45))
            return
        if self.c.outbox:
            box = self.c.outbox
            print('ROBOT:', box['remaining'], flush=True)
            timeout = min(600, max(60, len(box['remaining']) / 8 + 40))
            self.launch(
                'say',
                self.audio.request('say', timeout, text=box['remaining']),
                dict(id=box['id'], text=box['text'], kind=box['kind']),
            )
            return
        if self.c.phase in ('VISITOR', 'STAFF_REPLY', 'STAFF_CONFIRM'):
            print('LISTENING', self.c.phase, flush=True)
            self.launch(
                'listen', self.audio.request('listen', self.args.speech_wait + 75), self.c.phase
            )

    async def completed(self):
        job, kind, meta = self.job, self.kind, self.meta
        self.job = None
        self.kind = None
        self.meta = None
        try:
            result = job.result()
        except asyncio.CancelledError:
            return
        except Exception as exc:
            self.log('operation_error', kind=kind, detail=type(exc).__name__ + ': ' + str(exc))
            print('RECOVERABLE_ERROR:', kind, str(exc), flush=True)
            if kind == 'confirm':
                print(
                    'No reply was approved. Review the readback and use /confirm, or say it again.',
                    flush=True,
                )
            elif kind == 'turn':
                self.c.queue(
                    'I could not finish that answer. Please ask another question.',
                    'NOTICE',
                    'VISITOR',
                )
            elif kind in ('warm', 'check') or not self.audio.warm:
                self.c.data['paused'] = True
                print(
                    'AUDIO_PAUSED: session retained. Reconnect the EMEET and type /retry.',
                    flush=True,
                )
            else:
                self.need_health = True
                self.next_at = time.monotonic() + 2
                print(
                    'AUDIO_WAIT: recovering the selected EMEET; /pause and /quit remain available.',
                    flush=True,
                )
            self.persist()
            return
        self.log(
            'operation_result',
            kind=kind,
            seconds=round(time.monotonic() - self.started, 3),
            result=result,
        )
        if kind == 'warm':
            self.need_health = False
            print('SPEECH_READY', json.dumps(result, ensure_ascii=False), flush=True)
        elif kind == 'health':
            self.need_health = not bool(result.get('ready'))
            observation = (result.get('state'), result.get('ready'), result.get('error'))
            if observation != self.last_health:
                print('AUDIO_RECOVERY', json.dumps(result, ensure_ascii=False), flush=True)
                self.last_health = observation
            if self.need_health:
                self.next_at = time.monotonic() + 2
        elif kind == 'say':
            print(
                'PLAYBACK',
                json.dumps(
                    {
                        k: result.get(k)
                        for k in (
                            'playback_ok',
                            'canceled',
                            'error',
                            'playback_s',
                            'acoustic_verified',
                        )
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            if self.c.playback(result, meta['id']):
                self.last_spoken = meta['text']
                self.log.say('ROBOT', meta['text'])
            else:
                self.need_health = True
                self.next_at = time.monotonic() + 2
                print(
                    'AUDIO_WAIT: saved output will resume after duplex recovery; no new LLM call.',
                    flush=True,
                )
        elif kind == 'listen':
            self.next_at = time.monotonic() + 0.15
            if result.get('capture'):
                print('MIC_CAPTURE', json.dumps(result['capture']), flush=True)
            event = result.get('audio_event')
            text = result.get('text', '').strip()
            if event == 'DEVICE_ERROR':
                self.need_health = True
                self.next_at = time.monotonic() + 2
                print(
                    'AUDIO_WAIT: microphone recovery; this session and handoff phase are retained.',
                    flush=True,
                )
            elif event == 'SPEECH' and result.get('confident') and text:
                print('HEARD:', repr(text), flush=True)
                self.log.say('VISITOR' if meta == 'VISITOR' else 'SUPERVISOR', text)
                if meta == 'VISITOR':
                    self.launch('turn', self.engine.turn(self.c.session, text))
                elif meta == 'STAFF_REPLY':
                    self.c.staff_reply(text)
                elif meta == 'STAFF_CONFIRM':
                    self.launch(
                        'confirm',
                        classify_confirmation(self.engine.model, self.c.data['draft_reply'], text),
                        text,
                    )
            elif event in ('UNCLEAR_SPEECH', 'UTTERANCE_TRUNCATED'):
                self.c.queue(
                    'Please repeat that'
                    + (' in a shorter sentence.' if event == 'UTTERANCE_TRUNCATED' else '.'),
                    'NOTICE',
                    self.c.phase,
                )
            else:
                print('NO_CONFIDENT_SPEECH: no LLM call; keeping the conversation.', flush=True)
        elif kind == 'turn':
            print(
                'DIALOGUE',
                json.dumps(
                    {
                        k: result.get(k)
                        for k in (
                            'basis',
                            'handoff',
                            'receipt',
                            'outcome',
                            'seconds',
                            'model_calls',
                            'diagnostics',
                        )
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            self.c.accept_turn(result)
        elif kind == 'confirm':
            self.c.staff_confirmation(result, meta)
        self.persist()

    async def command(self, text):
        text = text.strip()
        if text in ('/status', '/help'):
            self.status() if text == '/status' else print(COMMANDS, flush=True)
            return
        known = (
            '/quit',
            'q',
            '/pause',
            '/retry',
            '/listen',
            '',
            '/depart',
            '/end',
            '/cancel-handoff',
            '/visitor',
            'v',
            '/confirm',
            '/redo',
            '/repeat',
            '/new',
        )
        if text not in known and not text.startswith(('/staff ', 's ', '/new ')):
            print(
                'Unknown command. Speak questions at the mic; type /help for controls.', flush=True
            )
            return
        if text.startswith(('/staff ', 's ')) and (
            self.c.phase != 'WAIT_SUPERVISOR' or self.c.outbox
        ):
            print('Not waiting for a supervisor yet.', flush=True)
            return
        if text in ('/visitor', 'v') and (self.c.phase != 'WAIT_VISITOR' or self.c.outbox):
            print('No confirmed supervisor exchange is ready for a visitor handoff.', flush=True)
            return
        if text == '/confirm' and (self.c.phase != 'STAFF_CONFIRM' or self.c.outbox):
            print('Wait until the supervisor readback finishes before confirming.', flush=True)
            return
        await self.stop_job()
        if text in ('/quit', 'q'):
            self.quitting = True
            self.persist()
            return
        if text == '/pause':
            self.c.data['paused'] = True
        elif text in ('/retry', '/listen', ''):
            self.c.data['paused'] = False
            self.need_health = self.audio.warm
            self.next_at = 0
        elif text in ('/depart', '/end'):
            self.c.depart()
        elif text.startswith(('/new ',)) or text == '/new':
            from .controller import Controller

            self.persist()
            name = text.split(' ', 1)[1].strip() if ' ' in text else self.args.name
            self.c = Controller(name, self.c.session['available'], self.c.people)
            self.c.greeting()
            self.next_at = 0
        elif text.startswith(('/staff ', 's ')):
            self.c.staff_arrived(text.split(' ', 1)[1].strip())
            self.c.data['paused'] = False
        elif text in ('/visitor', 'v'):
            self.c.visitor_arrived()
            self.c.data['paused'] = False
        elif text == '/confirm':
            self.c.staff_confirmation('CONFIRM', '/confirm', operator=True)
        elif text == '/redo':
            if self.c.phase not in ('STAFF_CONFIRM', 'STAFF_REPLY'):
                raise ValueError('Not recording a supervisor reply')
            self.c.data.update(outbox=None, draft_reply='', phase='STAFF_REPLY', paused=False)
        elif text == '/cancel-handoff':
            self.c.cancel_handoff()
        elif text == '/repeat':
            if self.c.outbox:
                self.c.data['paused'] = False  # existing unfinished audio has priority
            elif self.last_spoken:
                self.c.queue(self.last_spoken, 'REPEAT', self.c.phase)
                self.c.data['paused'] = False
            else:
                print('No fully played output yet.', flush=True)
        self.persist()

    async def run(self):
        print(COMMANDS, flush=True)
        reader = None
        loop = asyncio.get_running_loop()
        signals = []
        # SIGTERM/HUP also get a best-effort checkpoint and clean worker shutdown.
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            try:
                loop.add_signal_handler(
                    sig, lambda: self.console.queue.put_nowait(('/quit', time.monotonic()))
                )
                signals.append(sig)
            except (ValueError, NotImplementedError):
                pass
        try:
            while not self.quitting:
                self.show_phase()
                self.schedule()
                if reader is None:
                    reader = asyncio.create_task(self.console.get())
                jobs = {reader}
                if self.job:
                    jobs.add(self.job)
                ready, _ = await asyncio.wait(
                    jobs, timeout=0.2, return_when=asyncio.FIRST_COMPLETED
                )
                # Operator controls win over a simultaneous completed capture.
                if reader in ready:
                    line, _ = reader.result()
                    reader = None
                    try:
                        await self.command(line)
                    except Exception as exc:
                        print('COMMAND_ERROR:', str(exc), flush=True)
                if self.job and self.job in ready:
                    try:
                        await self.completed()
                    except Exception as exc:
                        self.log('controller_error', detail=type(exc).__name__ + ': ' + str(exc))
                        self.c.data['paused'] = True
                        self.persist()
                        print(
                            'CONTROLLER_PAUSED:',
                            str(exc),
                            '| /status, /retry, /new or /quit remain available.',
                            flush=True,
                        )
                if self.job and time.monotonic() >= self.notice:
                    print(
                        'WORKING',
                        self.kind,
                        'elapsed_s=' + str(round(time.monotonic() - self.started)),
                        flush=True,
                    )
                    self.notice = time.monotonic() + 5
        finally:
            await self.stop_job()
            if reader:
                reader.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await reader
            self.persist()
            for sig in signals:
                loop.remove_signal_handler(sig)
            self.console.close()
