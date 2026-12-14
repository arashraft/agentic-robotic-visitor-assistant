"""Private document search using existing frozen CUDA models; no audio code."""

import json, os, queue, signal, subprocess, threading, time, uuid
from pathlib import Path
from .corpus import Corpus, sentences


class TextWorker:
    def __init__(self, home, state, source):
        settings = json.loads((source / 'visitor_assistant_demo/settings.json').read_text())
        audio = Path(settings['audio_root']).resolve()
        self.log = (state / 'text_worker.log').open('a', buffering=1)
        self.lock = threading.Lock()
        self.q = queue.Queue()
        self.closed = False
        env = dict(
            os.environ,
            PYTHONDONTWRITEBYTECODE='1',
            HF_HUB_OFFLINE='1',
            TRANSFORMERS_OFFLINE='1',
            OMP_NUM_THREADS='2',
            XDG_CACHE_HOME=str(state / 'cache'),
        )
        command = [
            'bash',
            '-c',
            'set -e; export GO1_DEMO_ROOT="$1"; cd -- "$1"; source "$1/scripts/50_demo_env.sh"; exec python3 -B "$2" "$3" "$1" "$4"',
            'go1-read-only-text',
            str(audio),
            str(home / 'tools/text_worker.py'),
            str(source),
            str(state),
        ]
        self.proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
            start_new_session=True,
            env=env,
        )

        def reader():
            try:
                for line in self.proc.stdout:
                    try:
                        self.q.put(json.loads(line))
                    except ValueError:
                        self.log.write('Unexpected stdout: ' + line[:500])
            finally:
                self.q.put(None)

        self.thread = threading.Thread(target=reader, daemon=True)
        self.thread.start()

    def call(self, op, timeout=20, **kwargs):
        deadline = time.monotonic() + timeout
        if not self.lock.acquire(timeout=timeout):
            raise TimeoutError('Text model worker busy')
        try:
            if self.closed:
                raise RuntimeError('Text worker unavailable; restart console')
            key = uuid.uuid4().hex
            self.proc.stdin.write(json.dumps(dict(op=op, id=key, **kwargs)) + '\n')
            self.proc.stdin.flush()
            next_notice = time.monotonic() + 10
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('Text worker deadline reached')
                try:
                    r = self.q.get(timeout=min(1, remaining))
                    break
                except queue.Empty:
                    if time.monotonic() >= next_notice:
                        print('TEXT_WORKER_WAIT operation=' + op, flush=True)
                        next_notice = time.monotonic() + 10
            if not r or r.get('id') != key:
                raise RuntimeError('Worker exited or response mismatch; see text_worker.log')
            if not r.get('ok'):
                raise RuntimeError(r.get('error'))
            return r['result']
        except BaseException:
            self.close()
            raise
        finally:
            self.lock.release()

    def close(self):
        if self.closed:
            return
        self.closed = True
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(self.proc.pid, sig)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                continue
            break
        self.thread.join(timeout=1)
        for f in (self.proc.stdin, self.proc.stdout, self.log):
            f.close()


class Retrieval:
    """Retrieve current evidence before generation; history is a separate hint.

    Scores rank candidates; they are not calibrated truth or answerability scores.
    A GPU failure raises, rather than silently changing search methods or claiming
    that the database has no answer. worker=None is the explicit lexical test mode.
    """

    CONTEXT_CHARACTERS = 14000

    def __init__(self, corpus, worker=None):
        self.corpus = corpus
        self.worker = worker
        self.deadline = None

    def budget(self):
        remaining = 20 if self.deadline is None else min(20, self.deadline - time.monotonic())
        if remaining < 0.1:
            raise TimeoutError('Turn search deadline reached')
        return remaining

    def initialize(self, build=False):
        if not self.worker:
            return {'mode': 'LEXICAL_TEST_ONLY', 'documents': self.corpus.documents}
        c = self.corpus
        return self.worker.call(
            'build' if build else 'load',
            timeout=120,
            version=c.version,
            ids=list(c.rows),
            texts=[r.search for r in c.rows.values()] if build else [],
        )

    def record(self, id):
        r = self.corpus.rows[id]
        # Coverage lists are not negative findings. Keep factual uncertainty
        # in the body; the complete original remains in the Markdown source.
        body = ' '.join(s for s in sentences(r.text) if not s.startswith('Limits of this source:'))
        return dict(
            id=r.id,
            document=r.doc,
            kind=r.kind,
            title=r.title,
            section=r.heading,
            text=body,
            source=r.source,
            reviewed=r.reviewed,
            contacts=list(r.contacts),
            authority=list(r.authority),
            byline=r.byline,
            locator=r.locator,
            path=r.path,
            line=r.line,
            stop=r.stop,
        )

    @staticmethod
    def _size(value):
        return len(json.dumps(value, ensure_ascii=False, separators=(',', ':')))

    def _rank(self, query):
        import math

        if not isinstance(query, str) or not query.strip():
            return []
        query = query.strip()[:2600]
        c = self.corpus
        lex = c.lexical(query)
        dense = (
            self.worker.call('search', timeout=self.budget(), query=query, version=c.version)
            if self.worker
            else []
        )
        if not isinstance(dense, list) or any(
            not isinstance(i, str) or i not in c.rows for i in dense
        ):
            raise RuntimeError('Invalid dense-retrieval response')
        # RRF gives both retrievers access to the reranker; concatenating lexical
        # hits first used to truncate the dense candidates before reranking.
        fused = {}
        for ranked in (lex, dense):
            for rank, id in enumerate(dict.fromkeys(ranked)):
                if id in c.rows and c.rows[id].active():
                    fused[id] = fused.get(id, 0) + 1 / (60 + rank + 1)
        ids = sorted(fused, key=lambda i: fused[i], reverse=True)[:36]
        if not ids:
            return []
        scores = (
            self.worker.call(
                'rank', timeout=self.budget(), pairs=[[query, c.rows[i].search] for i in ids]
            )
            if self.worker
            else [fused[i] for i in ids]
        )
        if (
            not isinstance(scores, list)
            or len(scores) != len(ids)
            or any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in scores)
        ):
            raise RuntimeError('Invalid cross-encoder response')
        return sorted(zip(ids, scores), key=lambda x: x[1], reverse=True)
