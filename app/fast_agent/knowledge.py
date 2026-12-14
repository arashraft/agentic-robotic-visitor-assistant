"""Actual words -> frozen dense/lexical search -> passages with provenance."""

import asyncio
import re
import time
import threading
from collections import defaultdict
from pathlib import Path
import yaml
from .corpus import Corpus
from .retrieval import Retrieval, TextWorker


class Knowledge:
    """Own the reviewed corpus and serialize retrieval through one text-model worker."""

    def __init__(self, root, log=None):
        self.root = Path(root)
        self.log = log or (lambda *a, **k: None)
        self.corpus = Corpus(self.root / 'knowledge')
        self.backend = Retrieval(self.corpus)
        self.people = yaml.safe_load((self.root / 'contacts.yaml').read_text())['people']
        self.docs = defaultdict(list)
        for row in self.corpus.rows.values():
            if not row.active():
                continue
            if set(row.contacts) - set(self.people):
                raise ValueError('Unknown document contact: ' + row.doc)
            self.docs[row.doc].append(row)
        self.organization = 'lab-lab-overview'
        if self.organization not in self.docs:
            raise ValueError('Organization record is absent')
        self.mode = 'LEXICAL_TEST_ONLY'
        self.warned = False
        self._search_lock = threading.Lock()

    async def start(self, var, source, rebuild=False):
        """Initialize semantic retrieval; expose lexical fallback if it is unavailable."""
        worker = TextWorker(self.root, Path(var), Path(source))
        self.backend = Retrieval(self.corpus, worker)
        try:
            try:
                build = rebuild or not any(
                    (Path(var) / 'index').glob(self.corpus.version + '-*.npz')
                )
                value = await asyncio.to_thread(self.backend.initialize, build)
            except RuntimeError as exc:
                if not rebuild and (
                    'missing or stale' in str(exc) or 'identity mismatch' in str(exc)
                ):
                    # TextWorker closes on an error. Use a new worker and build
                    # this folder's private index, never the production index.
                    self.backend = Retrieval(
                        self.corpus, TextWorker(self.root, Path(var), Path(source))
                    )
                    value = await asyncio.to_thread(self.backend.initialize, True)
                else:
                    raise
            self.mode = 'CUDA_DENSE_LEXICAL_CROSS_ENCODER'
            return value
        except BaseException:
            await asyncio.to_thread(self.backend.worker.close)
            self.backend = Retrieval(self.corpus)
            self.mode = 'LEXICAL_FALLBACK'
            raise

    def entities(self, text):
        words = re.findall(r'[a-z0-9]+', text.casefold())
        phrases = {''.join(words[i : i + n]) for i in range(len(words)) for n in (1, 2, 3)}
        matches = []
        for doc, rows in self.docs.items():
            aliases = {a for r in rows for a in r.aliases}
            if any(
                len(re.sub('[^a-z0-9]', '', a.casefold())) >= 3
                and re.sub('[^a-z0-9]', '', a.casefold()) in phrases
                for a in aliases
            ):
                matches.append(doc)
        return matches

    def _search(self, query, focus_documents=None, original_query=None, strict_focus=False):
        # Canceling asyncio.to_thread cannot kill its Python thread. A late
        # search must not block the next turn or share a mutable GPU backend.
        if not self._search_lock.acquire(blocking=False):
            isolated = Knowledge(self.root, self.log)
            isolated.mode = 'LEXICAL_FALLBACK_BUSY'
            value = isolated._search(query, focus_documents, original_query, strict_focus)
            value['error'] = (
                'Previous GPU search still completing; used independent lexical search.'
            )
            return value
        try:
            return self._search_locked(query, focus_documents, original_query, strict_focus)
        finally:
            self._search_lock.release()

    def _search_locked(self, query, focus_documents=None, original_query=None, strict_focus=False):
        start = time.monotonic()
        self.backend.deadline = start + 3.5
        error = None
        current = original_query if original_query is not None else query
        # Only an entity actually named in the current message can restrict
        # documents. A model-selected historical reference is fallible evidence
        # for ranking, never permission to suppress the current-query search.
        named = list(dict.fromkeys(self.entities(current)))
        hints = list(dict.fromkeys(focus_documents or []))[:3]
        if any(d not in self.docs for d in hints):
            raise ValueError('Unknown reference document')
        scope = named
        scope_mode = (
            'EXPLICIT_CURRENT'
            if named
            else ('HISTORY_HINT_WITH_CURRENT_SEARCH' if hints else 'CURRENT_PLUS_BACKGROUND')
        )

        def ranks():
            direct = self.backend._rank(current)
            contextual = self.backend._rank(query) if query != current and not named else direct
            return direct, contextual

        try:
            ranked, contextual = ranks()
        except Exception as exc:
            error = type(exc).__name__ + ': ' + str(exc)
            if self.backend.worker:
                try:
                    self.backend.worker.close()
                except Exception:
                    pass
            self.backend = Retrieval(self.corpus)
            self.mode = 'LEXICAL_FALLBACK'
            ranked, contextual = ranks()
        selected = []
        routes = {}
        required_current = []

        def add(pid, origin):
            if pid not in self.corpus.rows or not self.corpus.rows[pid].active():
                return
            if pid not in routes:
                selected.append((pid, origin))
                routes[pid] = []
            if origin not in routes[pid]:
                routes[pid].append(origin)

        def diverse(order, limit, origin):
            docs = []
            for pid, _ in order:
                doc = self.corpus.rows[pid].doc
                if doc in docs:
                    continue
                docs.append(doc)
                add(pid, origin)
                if len(docs) >= limit:
                    break
            return docs

        if scope:
            for doc in scope:
                ranked_here = [i for i, _ in ranked if self.corpus.rows[i].doc == doc]
                for pid in list(dict.fromkeys(ranked_here + [r.id for r in self.docs[doc]]))[:4]:
                    add(pid, 'EXPLICIT_CURRENT_SUBJECT')
        else:
            # Reserve actual current-query passages before adding history. The
            # budget cannot silently remove them in favor of an old topic.
            used_docs = diverse(ranked, 3, 'CURRENT_QUERY')
            required_current = [pid for pid, _ in selected]
            by_hint = []
            for doc in hints:
                ranked_here = [i for i, _ in contextual if self.corpus.rows[i].doc == doc]
                by_hint.append(
                    list(dict.fromkeys(ranked_here + [r.id for r in self.docs[doc]]))[:4]
                )
            for section in range(4):
                for ids in by_hint:
                    if section < len(ids):
                        add(ids[section], 'HISTORY_HINT')
            diverse(ranked, 5, 'CURRENT_QUERY')
            if query != current and not hints:
                diverse(contextual, 3, 'CONTEXTUAL_QUERY')
            if used_docs:
                for pid, _ in ranked:
                    if self.corpus.rows[pid].doc == used_docs[0]:
                        add(pid, 'SAME_DOCUMENT_SECTION')
                    if len(selected) >= 10:
                        break
        org = self.docs[self.organization][0]
        rows = []
        total = 0
        included = set()
        omitted = []
        for pid, origin in [(org.id, 'ORGANIZATION')] + selected:
            if pid in included:
                continue
            rec = self.backend.record(pid)
            if total + len(rec['text']) > 6400 or len(rows) >= 13:
                omitted.append(pid)
                continue
            included.add(pid)
            total += len(rec['text'])
            rec.update(
                passage_id=pid,
                id='S' + str(len(rows) + 1),
                origin=origin,
                retrieval_routes=routes.get(pid, [origin]),
            )
            rows.append(rec)
        # Context-first presentation supports genuine pronouns, while reserved
        # current-query evidence remains present. The strict_focus
        # argument now means this ordering preference, not an exclusive filter.
        if hints and strict_focus and not named:
            rows.sort(
                key=lambda r: (
                    0
                    if r['origin'] == 'ORGANIZATION'
                    else (1 if 'HISTORY_HINT' in r['retrieval_routes'] else 2)
                )
            )
            for n, row in enumerate(rows, 1):
                row['id'] = 'S' + str(n)
        current_delivered = [
            r['passage_id'] for r in rows if 'CURRENT_QUERY' in r['retrieval_routes']
        ]
        hinted_delivered = [
            r['passage_id'] for r in rows if 'HISTORY_HINT' in r['retrieval_routes']
        ]
        out = dict(
            sources=rows,
            query=query,
            original_query=current,
            mode=self.mode,
            error=error,
            hint_documents=hints,
            contextual_search=query != current and not bool(named),
            scope_mode=scope_mode,
            current_query_searched_independently=True,
            exclusive_document_filter=named,
            required_current_passages=required_current,
            delivered_current_passages=current_delivered,
            delivered_hint_passages=hinted_delivered,
            current_evidence_retained=all(pid in included for pid in required_current),
            omitted_for_budget=omitted,
            focus_documents=scope,
            seconds=round(time.monotonic() - start, 4),
        )
        self.log('retrieval', **out)
        return out

    async def search(self, query, focus_documents=None, original_query=None, strict_focus=False):
        """Search with a deadline while preserving current-query evidence alongside hints."""
        return await asyncio.to_thread(
            self._search, query, focus_documents, original_query, strict_focus
        )

    def handoff_choices(self, sources):
        """One choice binds a person to a source document and its passage IDs."""
        groups = {}
        for row in sources:
            if row['origin'] == 'ORGANIZATION' or row.get('kind') == 'organization':
                continue
            for person in row['contacts']:
                if person not in self.people:
                    continue
                key = (person, row['document'])
                item = groups.setdefault(
                    key,
                    dict(
                        person=person,
                        name=self.people[person]['name'],
                        document=row['document'],
                        title=row['title'],
                        authority=row['authority'],
                        source_ids=[],
                    ),
                )
                if row['id'] not in item['source_ids']:
                    item['source_ids'].append(row['id'])
        return {'H' + str(n): row for n, row in enumerate(groups.values(), 1)}

    def topic_names(self, documents):
        return [
            dict(
                document=d,
                title=self.docs[d][0].title,
                aliases=list(self.docs[d][0].aliases),
                kind=self.docs[d][0].kind,
            )
            for d in documents[:3]
            if d in self.docs
        ]

    def options(self, sources, available):
        options = {}
        for row in sources:
            if row['origin'] in ('ORGANIZATION', 'PREVIOUS_USER_REFERENCE_ONLY'):
                continue
            for person in row['contacts']:
                if person not in self.people:
                    continue
                item = options.setdefault(
                    person,
                    dict(
                        person=person,
                        name=self.people[person]['name'],
                        available=person in available,
                        evidence=[],
                    ),
                )
                item['evidence'].append(
                    dict(
                        source_id=row['id'],
                        passage_id=row['passage_id'],
                        document=row['document'],
                        title=row['title'],
                        authority=row['authority'],
                        origin=row['origin'],
                    )
                )
        # One option per human, not one vote per retrieved passage. Ranking is
        # semantic; availability never substitutes for subject expertise.
        return {p: options[p] for p in sorted(options)}

    def prompt_sources(self, sources):
        """Prepare provenance-bearing evidence records for the answer model."""
        keys = (
            'id',
            'document',
            'kind',
            'title',
            'section',
            'text',
            'byline',
            'contacts',
            'authority',
            'origin',
            'retrieval_routes',
        )
        return [{k: r[k] for k in keys} for r in sources]

    async def close(self):
        if self.backend.worker:
            await asyncio.to_thread(self.backend.worker.close)
