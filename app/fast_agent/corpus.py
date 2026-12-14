"""Markdown documents are the source of truth. This module has no visitor questions or project names."""

from __future__ import annotations
import hashlib, json, math, re, unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
import yaml


class UniqueKeyLoader(yaml.SafeLoader):
    """Reject ambiguous metadata instead of silently overwriting repeated keys."""


def _unique_mapping(loader, node, deep=False):
    values = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str):
            raise ValueError('Metadata keys must be text')
        if key in values:
            raise ValueError('Repeated YAML metadata key: ' + key)
        values[key] = loader.construct_object(value_node, deep=deep)
    return values


UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()
    ).hexdigest()


def tokens(text):
    s = unicodedata.normalize('NFKC', text).casefold()
    words = re.findall(r'[^\W_]+(?:[-‐‑–][^\W_]+)*', s, re.UNICODE)
    out = []
    for w in words:
        p = re.split('[-‐‑–]', w)
        for k in [''.join(p)] + p if len(p) > 1 else p:
            if k in STOP:
                continue
            out.append(k[:-1] if len(k) > 4 and k.endswith('s') and not k.endswith('ss') else k)
    return out


STOP = set(
    "a an the do does did to at as of your you i our was are is and or for by in that the there it this their then we have has have can could be how what about with on from me tell please which would did anyone my into so".split()
)


def shorttext(s):
    return ' '.join(str(s).split())


def clip(s, n):
    return shorttext(s)[:n]


def sentences(s):
    return [
        u.strip()
        for u in re.split(
            r'(?<!Dr\.)(?<!Mr\.)(?<!Ms\.)(?<!Prof\.)(?<!\b[A-Z]\.)(?<=[.!?])\s+(?=[A-Z“0-9])',
            shorttext(s),
        )
        if u.strip()
    ]


def sl(s):
    return re.sub('[^a-z0-9]+', '-', s.casefold()).strip('-')[:80]


def iso(s):
    return date.fromisoformat(str(s)).isoformat() if s else ''


def ids(s):
    if not s:
        return ()
    return tuple(
        str(x).strip() for x in (s if isinstance(s, list) else str(s).split(',')) if str(x).strip()
    )


@dataclass(frozen=True)
class Passage:
    id: str
    doc: str
    title: str
    kind: str
    heading: str
    text: str
    path: str
    line: int
    stop: int
    source: str
    locator: str
    reviewed: str
    expires: str
    contacts: tuple
    authority: tuple
    level: str
    byline: str
    aliases: tuple = ()
    tags: tuple = ()
    coverage: str = ""

    @property
    def search(self):
        return ' | '.join(
            x
            for x in (
                self.title,
                self.kind,
                self.heading,
                self.byline,
                " ".join(self.aliases),
                " ".join(self.tags),
                self.text,
            )
            if x
        )

    def active(self, today=None):
        d = (today or date.today()).isoformat()
        return self.reviewed <= d and (not self.expires or d <= self.expires)

    def ref(self):
        return {
            k: getattr(self, k)
            for k in (
                'id',
                'doc',
                'title',
                'heading',
                'source',
                'locator',
                'path',
                'line',
                'stop',
                'reviewed',
                'level',
                'coverage',
            )
        }


ALLOWED = {
    'id',
    'title',
    'kind',
    'source',
    'reviewed',
    'expires',
    'contacts',
    'authority',
    'level',
    'byline',
    'status',
    'locator',
    'aliases',
    'tags',
    'coverage',
    'schema',
    'sources',
}
KINDS = {'paper', 'project', 'profile', 'policy', 'technical', 'organization', 'demo'}


def read_metadata(path, base):
    """Read portable Markdown + YAML. No model, network, or executable directives."""
    path = Path(path)
    base = Path(base)
    if path.is_symlink() or not path.resolve().is_relative_to(base.resolve()):
        raise ValueError('Linked source: ' + str(path))
    if path.stat().st_size > 2_000_000:
        raise ValueError('Document exceeds 2 MB: ' + str(path))
    lines = path.read_text(encoding='utf-8').splitlines()
    if not lines or lines[0] != '---' or '---' not in lines[1:80]:
        raise ValueError('Missing Markdown front matter: ' + str(path))
    end = lines.index('---', 1)
    m = yaml.load('\n'.join(lines[1:end]), Loader=UniqueKeyLoader)
    if not isinstance(m, dict) or set(m) - ALLOWED:
        raise ValueError('Unexpected source metadata: ' + str(path))
    if m.get('status', 'approved') not in ('draft', 'approved', 'archived'):
        raise ValueError('Invalid status: ' + str(path))
    if m.get('schema', 1) != 1:
        raise ValueError('Unsupported KB schema: ' + str(path))
    if not m.get('source') and m.get('sources'):
        if not isinstance(m['sources'], list) or not all(
            isinstance(x, str) and x.strip() for x in m['sources']
        ):
            raise ValueError('sources must be a non-empty list of strings: ' + str(path))
        m['source'] = '; '.join(m['sources'])
    if (
        not all(m.get(k) for k in ('id', 'source', 'reviewed', 'title', 'kind'))
        or not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,95}', str(m['id']))
        or m['kind'] not in KINDS
    ):
        raise ValueError('Invalid document identity: ' + str(path))
    for field in ('aliases', 'tags', 'contacts', 'authority'):
        value = m.get(field, [])
        if not isinstance(value, (str, list)) or (
            isinstance(value, list) and not all(isinstance(v, str) and v.strip() for v in value)
        ):
            raise ValueError(field + ' must be a string list: ' + str(path))
    if any(not isinstance(m[k], str) for k in ('id', 'source', 'title', 'kind')):
        raise ValueError('Identity fields must be text: ' + str(path))
    iso(m['reviewed'])
    iso(m.get('expires'))
    return m, lines, end


def parse_file(path, base, include_inactive=False):
    path = Path(path)
    base = Path(base)
    m, lines, end = read_metadata(path, base)
    if not include_inactive and m.get('status', 'approved') != 'approved':
        return []
    out = []
    heading = str(m['title'])
    meta = {}
    blocks = []
    buf = []
    first = end + 2
    occurrences = Counter()

    def flush():
        nonlocal buf
        if buf:
            blocks.append((first, first + len(buf) - 1, shorttext(' '.join(buf))))
            buf = []

    def section():
        flush()
        if not blocks:
            return
        d = dict(m, **meta)
        d['reviewed'] = iso(d['reviewed'])
        d['expires'] = iso(d.get('expires'))
        if d['expires'] and d['expires'] < d['reviewed']:
            raise ValueError('Review interval is reversed')
        if d.get('authority') and m['kind'] != 'policy':
            raise ValueError('Administrative authority requires a policy document')
        # Keep paragraphs within headings with a bounded text window. A sentence
        # split across windows retains line citation; no crossing source/section boundaries.
        acc = []
        bounds = []
        prev_size = 0

        def emit():
            if not acc:
                return
            body = ' '.join(acc)
            # Inserting an unrelated section must not change an existing chunk ID.
            key = (heading, body)
            occurrence = occurrences[key]
            occurrences[key] += 1
            uid = m['id'] + ':' + digest([heading, body, occurrence])[:14]
            out.append(
                Passage(
                    uid,
                    m['id'],
                    str(m['title']),
                    m['kind'],
                    heading,
                    body,
                    str(path.relative_to(base)),
                    min(z[0] for z in bounds),
                    max(z[1] for z in bounds),
                    str(d['source']),
                    str(d.get('locator') or heading),
                    d['reviewed'],
                    d['expires'],
                    ids(d.get('contacts')),
                    ids(d.get('authority')),
                    str(d.get('level', 'source note')),
                    str(d.get('byline', '')),
                    ids(d.get('aliases')),
                    ids(d.get('tags')),
                    str(d.get('coverage', '')),
                )
            )

        for a, b, para in blocks:
            for sentence in sentences(para):
                words = sentence.split()
                for j in range(0, len(words), 135):
                    part = ' '.join(words[j : j + 135])
                    cnt = len(part.split())
                    if acc and prev_size + cnt > 150:
                        emit()
                        acc = []
                        bounds = []
                        prev_size = 0
                    acc.append(part)
                    bounds.append((a, b))
                    prev_size += cnt
        emit()
        blocks.clear()

    for n, line in enumerate(lines[end + 1 :], end + 2):
        if line.startswith('#'):
            section()
            heading = shorttext(line.lstrip('#')) or m['title']
            meta = {}
        elif re.match(
            r'^> (?:source|locator|reviewed|expires|contacts|authority|level|byline|coverage|aliases|tags):',
            line,
        ):
            if blocks or buf:
                raise ValueError('Section metadata must precede body: ' + str(path))
            k, v = line[2:].split(':', 1)
            meta[k] = v.strip()
        elif not line.strip():
            flush()
        elif line.startswith('Limits of this source:'):
            # Coverage lists describe absent documentation, not absent work.
            # They remain source metadata; explicit factual caveats in prose stay intact.
            flush()
            meta['coverage'] = '; '.join(
                filter(None, [meta.get('coverage', ''), line.partition(':')[2].strip()])
            )
        else:
            if not buf:
                first = n
            buf.append(line)
    section()
    if not out:
        raise ValueError('Empty approved document: ' + str(path))
    return out


class Corpus:
    def __init__(self, root):
        base = Path(root).resolve()
        items = []
        docids = set()
        allids = set()
        for file in sorted(base.rglob('*.md')):
            metadata, _, _ = read_metadata(file, base)
            if metadata['id'] in allids:
                raise ValueError('Duplicate document: ' + metadata['id'])
            allids.add(metadata['id'])
            batch = parse_file(file, base)
            if not batch:
                continue
            if batch[0].doc in docids:
                raise ValueError('Duplicate document: ' + batch[0].doc)
            docids.add(batch[0].doc)
            items += batch
        if not items:
            raise ValueError(f'No approved Markdown sources under {base}')
        if len(items) > 20000:
            raise ValueError('Stationary index limit: 20,000 passages')
        self.rows = {r.id: r for r in items}
        self.version = digest([asdict(r) for r in items])
        self.documents = len(docids)
        self.root = base
        self.inv = defaultdict(dict)
        self.length = {}
        for r in items:
            ts = tokens(r.search)
            self.length[r.id] = len(ts)
            for k, v in Counter(ts).items():
                self.inv[k][r.id] = v
        self.avg = sum(self.length.values()) / len(items)

    def lexical(self, q, n=18):
        scores = Counter()
        for k in set(tokens(q)):
            col = self.inv.get(k, {})
            weight = math.log1p((len(self.rows) - len(col) + 0.5) / (len(col) + 0.5))
            for i, tf in col.items():
                scores[i] += (
                    weight
                    * (tf * 2.2)
                    / (tf + 1.2 * (0.25 + 0.75 * self.length[i] / max(1.0, self.avg)))
                )
        return [i for i, _ in scores.most_common() if self.rows[i].active()][:n]

    def directory(self, seen=(), n=7):
        # Derive a diversified list from sources, never a hand-authored answer.
        available = [
            r
            for r in self.rows.values()
            if r.active() and r.kind in ('project', 'paper', 'demo') and r.doc not in seen
        ]
        docs = {}
        for r in available:
            docs.setdefault(r.doc, r)
        cats = defaultdict(list)
        for r in docs.values():
            cats[r.kind].append(r.id)
        seq = []
        order = ('project', 'demo', 'paper')
        while len(seq) < n and any(cats.values()):
            for k in order:
                if cats[k]:
                    seq.append(cats[k].pop(0))
        return seq[:n]
