"""One local Ollama model, one attempt per call, cancellable bounded transport."""

import asyncio
import json
import time
import httpx

BASE = 'qwen3:4b-instruct-2507-q4_K_M'
FINE = 'go1-visitor-r8-audio:f16-757b07ddbaf7901a'


class GenerationError(RuntimeError):
    def __init__(self, message, partial='', recoverable=False, complete_text=False):
        super().__init__(message)
        self.partial = partial
        self.recoverable = recoverable
        self.complete_text = complete_text


class Model:
    DRAIN_SECONDS = 6.0

    def __init__(self, name='base', log=None, client=None):
        self.name = {'base': BASE, 'r8': FINE}.get(name, name)
        self.log = log or (lambda *a, **k: None)
        self.http = client or httpx.AsyncClient(
            base_url='http://127.0.0.1:11434', trust_env=False, timeout=httpx.Timeout(10, connect=2)
        )
        self.calls = 0
        self.lock = asyncio.Lock()
        self.recovery = None

    async def request(self, path, body=None, timeout=8):
        async def run():
            response = await (
                self.http.get(path) if body is None else self.http.post(path, json=body)
            )
            response.raise_for_status()
            data = response.json()
            if data.get('error'):
                raise GenerationError(str(data['error']))
            return data

        return await asyncio.wait_for(run(), timeout)

    async def check(self, switch=False):
        tags = (await self.request('/api/tags')).get('models', [])
        match = next((r for r in tags if self.name in (r.get('name'), r.get('model'))), None)
        if not match:
            raise GenerationError(
                'Model is not installed: ' + self.name + '. No download attempted.'
            )
        info = await self.request('/api/show', {'model': self.name})
        if any(x.get('remote_host') or x.get('remote_model') for x in (match, info)):
            raise GenerationError('Only local models are supported.')
        loaded = (await self.request('/api/ps')).get('models', [])
        others = [
            r.get('name', r.get('model'))
            for r in loaded
            if self.name not in (r.get('name'), r.get('model'))
        ]
        # Validate the entire set before changing any residency.
        if others and (not switch or any(n not in (BASE, FINE) for n in others)):
            raise GenerationError(
                'Other resident models: '
                + ', '.join(others)
                + '. Stop them first, or use --switch-model for the two visitor models.'
            )
        for name in others:
            await self.request(
                '/api/generate', {'model': name, 'stream': False, 'keep_alive': 0}, timeout=15
            )
        if others:
            remaining = (await self.request('/api/ps')).get('models', [])
            if any(self.name not in (r.get('name'), r.get('model')) for r in remaining):
                raise GenerationError('Other-model unload not confirmed; no generation started.')
        self.log('model_metadata', installed=match, show=info)
        return dict(model=self.name, installed=True, download=False, other_models_stopped=others)

    async def generate(self, messages, schema, seconds, tokens=320, stage='answer'):
        if seconds <= 0.1:
            raise TimeoutError('Turn deadline reached before ' + stage)
        if self.recovery and not self.recovery.done():
            # Wait briefly within this call's budget, never indefinitely or
            # concurrently with a draining request or an exceptional runner reset.
            began = time.monotonic()
            try:
                await asyncio.wait_for(asyncio.shield(self.recovery), min(1.0, seconds / 4))
            except asyncio.TimeoutError:
                raise GenerationError(
                    'The previous request is finishing cleanup; the console remains ready.'
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            seconds -= time.monotonic() - began
        if self.recovery and self.recovery.done():
            error = None if self.recovery.cancelled() else self.recovery.exception()
            if error:
                # An unload/probe failure is not a permanent language-session
                # lock. The next fresh request gets its own bounded attempt.
                self.log('model_recovery_warning', detail=str(error), next_request_allowed=True)
            self.recovery = None
        async with self.lock:
            self.calls += 1
            body = dict(
                model=self.name,
                messages=messages,
                stream=True,
                keep_alive=-1,
                options=dict(
                    temperature=0,
                    seed=42,
                    top_p=0.8,
                    top_k=20,
                    min_p=0,
                    repeat_penalty=1,
                    num_ctx=8192,
                    num_predict=tokens,
                ),
            )
            if schema is not None:
                body['format'] = schema
            self.log('model_input', stage=stage, payload=body)
            start = time.monotonic()
            completed = False
            parts = []
            first = None

            async def read():
                nonlocal completed, first
                size = 0
                async with self.http.stream(
                    'POST',
                    '/api/chat',
                    json=body,
                    timeout=httpx.Timeout(seconds + self.DRAIN_SECONDS, connect=2),
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        if len(line) > 1000000:
                            raise GenerationError('Oversize response line')
                        data = json.loads(line)
                        if data.get('error'):
                            raise GenerationError(str(data['error']))
                        msg = data.get('message', {})
                        if msg.get('tool_calls'):
                            raise GenerationError('Unexpected tool proposal; no actions executed')
                        content = msg.get('content', '')
                        if content and first is None:
                            first = time.monotonic() - start
                        size += len(content)
                        if size > 18000:
                            raise GenerationError('Response size limit')
                        parts.append(content)
                        if data.get('done'):
                            completed = True
                            raw = ''.join(parts)
                            self.log(
                                'model_output',
                                stage=stage,
                                raw=raw,
                                seconds=time.monotonic() - start,
                                first_token_s=first,
                                timing={k: v for k, v in data.items() if k != 'message'},
                            )
                            if data.get('done_reason') == 'length' and stage != 'warmup':
                                raise GenerationError(
                                    'Response reached its token budget', raw, recoverable=True
                                )
                            if schema is None:
                                return raw
                            try:
                                return json.loads(raw)
                            except (ValueError, TypeError) as exc:
                                raise GenerationError(
                                    'Model finished with invalid JSON',
                                    raw,
                                    recoverable=True,
                                    complete_text=True,
                                ) from exc
                raise GenerationError(
                    'Response ended without completion', ''.join(parts), recoverable=True
                )

            reader = asyncio.create_task(read())
            try:
                # A visitor deadline does not have to terminate the server stream.
                # Keep consuming briefly so normal completion releases its slot.
                return await asyncio.wait_for(asyncio.shield(reader), seconds)
            except asyncio.CancelledError:
                raise
            except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
                raw = ''.join(parts)
                self.log(
                    'model_incomplete',
                    stage=stage,
                    raw=raw,
                    seconds=time.monotonic() - start,
                    first_token_s=first,
                    reason='TIME_LIMIT',
                )
                raise GenerationError(
                    'Generation time limit reached', raw, recoverable=True
                ) from exc
            except (httpx.TransportError, ValueError) as exc:
                raise GenerationError(
                    'Model transport interrupted: ' + str(exc), ''.join(parts), recoverable=True
                ) from exc
            finally:
                if not completed:
                    # Late bytes are diagnostics only: the abandoned turn never
                    # receives them and cannot execute a late supervisor action.
                    self.recovery = asyncio.create_task(self._finish_interrupted(reader, stage))
                    self.recovery.add_done_callback(
                        lambda t: t.exception() if not t.cancelled() else None
                    )

    async def _finish_interrupted(self, reader, stage):
        self.log(
            'model_drain_started',
            stage=stage,
            model=self.name,
            grace_s=self.DRAIN_SECONDS,
            automatic_question_replay=False,
        )
        try:
            try:
                await asyncio.wait_for(asyncio.shield(reader), self.DRAIN_SECONDS)
            except (asyncio.TimeoutError, httpx.TimeoutException):
                # Only a stream that cannot finish in the extra window is reset.
                # Restore residency before allowing the next short-budget call.
                self.log('model_drain_timeout', stage=stage, model=self.name)
                reader.cancel()
                try:
                    await reader
                except (Exception, asyncio.CancelledError):
                    pass
                await self._release()
                return
            except Exception as exc:
                # EOF, malformed JSON or a completed token-limited answer does
                # not establish a broken model process. Keep the next turn usable.
                self.log('model_drain_finished_with_error', stage=stage, detail=str(exc))
            self.log('model_drain_completed', stage=stage, model=self.name, unload_requested=False)
        except asyncio.CancelledError:
            reader.cancel()
            try:
                await reader
            except (Exception, asyncio.CancelledError):
                pass
            raise

    async def _release(self):
        self.log('model_recovery_started', model=self.name)
        await self.request(
            '/api/generate', {'model': self.name, 'keep_alive': 0, 'stream': False}, timeout=5
        )
        loaded = (await self.request('/api/ps', timeout=2)).get('models', [])
        if any(self.name in (r.get('name'), r.get('model')) for r in loaded):
            raise GenerationError('Selected model is still resident after release')
        self.log('model_recovery_rewarm', model=self.name)
        await self.request(
            '/api/generate',
            {'model': self.name, 'keep_alive': -1, 'stream': False, 'options': {'num_ctx': 8192}},
            timeout=25,
        )
        loaded = (await self.request('/api/ps', timeout=2)).get('models', [])
        if not any(self.name in (r.get('name'), r.get('model')) for r in loaded):
            raise GenerationError(
                'Model reload was not confirmed; a fresh bounded request is still allowed'
            )
        self.log('model_recovery_completed', model=self.name, rewarmed=True)

    async def recover(self):
        if self.recovery and not self.recovery.done():
            await asyncio.wait_for(asyncio.shield(self.recovery), 10)
        else:
            await self._release()
        self.recovery = None

    async def warm(self):
        return await self.generate(
            [{'role': 'user', 'content': 'Reply OK.'}], None, 60, 8, 'warmup'
        )

    async def close(self):
        if self.recovery and not self.recovery.done():
            try:
                await asyncio.wait_for(asyncio.shield(self.recovery), 2)
            except (Exception, asyncio.CancelledError):
                self.recovery.cancel()
                try:
                    await self.recovery
                except (Exception, asyncio.CancelledError):
                    pass
        await self.http.aclose()
