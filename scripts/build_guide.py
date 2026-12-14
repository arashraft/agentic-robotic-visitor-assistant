#!/usr/bin/env python3
"""Build offline project documentation from Markdown, architecture data and source.

Uses only the Python standard library. The generated page makes no network
requests for scripts/fonts and keeps the GitHub Markdown as the primary text.
"""
import ast
import html
import base64
import json
import posixpath
import re
from pathlib import Path
from urllib.parse import quote
from build_reference import catalog

ROOT = Path(__file__).resolve().parents[1]


def slug(text):
    return re.sub(r'\s+', '-', re.sub(r'[^\w\s-]', '', text.strip().lower()))


def pages(root, modules):
    rows = [
        ('overview', 'Project overview', 'Project', 'README.md'),
        ('architecture', 'Architecture', 'Project', 'docs/architecture.md'),
        ('dialogue-architecture', 'Dialogue architecture', 'Project', 'docs/dialogue-architecture.md'),
        ('requirements', 'Requirements', 'Setup & operation', 'docs/requirements.md'),
        ('installation', 'Installation', 'Setup & operation', 'docs/installation.md'),
        ('usage', 'Using the robot', 'Setup & operation', 'docs/usage.md'),
        ('configuration', 'Configuration', 'Setup & operation', 'docs/configuration.md'),
        ('modules', 'Module reference', 'Code & development', 'docs/modules.md'),
        ('development', 'Modify & extend', 'Code & development', 'docs/development.md'),
        ('knowledge-base', 'Knowledge base', 'Code & development', 'docs/knowledge-base.md'),
    ]
    rows += [('module-' + m['id'], m['title'], 'Modules', m['doc']) for m in modules]
    rows += [
        ('models', 'Model assets', 'Reference', 'docs/models.md'),
        ('troubleshooting', 'Troubleshooting', 'Reference', 'docs/troubleshooting.md'),
        ('file-reference', 'File reference', 'Reference', 'docs/file-reference.md'),
        ('demo-video', 'Demonstration', 'Project', 'docs/demo-video.md'),
    ]
    return [dict(id=i, title=t, group=g, path=p) for i, t, g, p in rows]


class Renderer:
    """Render the Markdown subset used here, resolving links within the offline file."""

    def __init__(self, root, page_list, sources, diagrams, modules=()):
        self.root = root
        self.page_ids = {p['path']: p['id'] for p in page_list}
        self.sources = sources
        self.source_map = {s['path']: s for s in sources}
        self.diagrams = diagrams
        self.modules = modules
        self.headings = []
        self.heading_counts = {}

    def inline(self, value, page):
        held = []

        def hold(markup):
            held.append(markup)
            return f'INLINEHOLD{len(held)-1}END'

        value = re.sub(
            r'`([^`]+)`', lambda m: hold('<code>' + html.escape(m[1]) + '</code>'), value
        )

        def link(match):
            label, target = match[1], match[2]
            attrs = ''
            if re.match(r'https?://', target):
                href = target
                attrs = ' target="_blank" rel="noopener noreferrer"'
            else:
                path, _, anchor = target.partition('#')
                path = (
                    posixpath.normpath(posixpath.join(posixpath.dirname(page['path']), path))
                    if path
                    else page['path']
                )
                if path == 'docs/index.html':
                    href = '#overview'
                elif path in self.page_ids:
                    href = '#' + self.page_ids[path] + ('--' + anchor if anchor else '')
                else:
                    local = self.root / path
                    if local.is_dir():
                        href = '#source?folder=' + quote(path, safe='')
                    elif path in self.source_map:
                        href = '#source?file=' + quote(path, safe='')
                    elif local.is_file():
                        try:
                            source = local.read_text()
                        except UnicodeError:
                            source = 'Binary asset; open this file in the repository: ' + path
                        owner = next((m for m in self.modules if path in m.get('tests', [])), None)
                        definitions = []
                        if local.suffix == '.py':
                            definitions = [dict(name=n.name, line=n.lineno) for n in ast.parse(source).body
                                           if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))]
                        entry = dict(
                            path=path,
                            title=local.name,
                            group='Tests' if owner else 'Repository reference',
                            detail=('Regression tests for ' + owner['title']) if owner else 'Supporting project file',
                            symbols=[d['name'] for d in definitions],
                            definitions=definitions,
                            module=owner['id'] if owner else 'setup',
                            source=source,
                        )
                        self.sources.append(entry)
                        self.source_map[path] = entry
                        href = '#source?file=' + quote(path, safe='')
                    else:
                        raise ValueError(f'Broken link in {page["path"]}: {target}')
                if href.startswith('#source?file=') and anchor:
                    line = re.fullmatch(r'L([1-9][0-9]*)', anchor)
                    if not line:
                        raise ValueError(f'Unsupported source anchor in {page["path"]}: {target}')
                    if int(line[1]) > len(self.source_map[path]['source'].splitlines()):
                        raise ValueError(f'Source line out of bounds: {target}')
                    href += '&line=' + line[1]
            return hold(
                '<a href="'
                + html.escape(href, quote=True)
                + '"'
                + attrs
                + '>'
                + html.escape(label)
                + '</a>'
            )

        value = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', link, value)
        value = html.escape(value)
        value = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', value)
        value = re.sub(r'(?<!\*)\*([^*]+)\*(?!\*)', r'<em>\1</em>', value)
        for i, markup in enumerate(held):
            value = value.replace(f'INLINEHOLD{i}END', markup)
        return value

    def diagram(self, code, page, index):
        diagram = next((d for d in self.diagrams if d['mermaid'].strip() == code.strip()), None)
        if diagram is None:
            raise ValueError('Unregistered/changed architecture diagram in ' + page['path'])
        marker = f'arrow-{page["id"]}-{index}'
        nodes = {n['id']: n for n in diagram['nodes']}
        edges, labels = [], []
        for edge in diagram['edges']:
            route = edge if isinstance(edge, dict) else dict(start=edge[0], finish=edge[1])
            start, finish = route['start'], route['finish']
            a, b = nodes[start], nodes[finish]
            # Explicit routes keep labelled branches and return loops clear of nodes.
            x1, y1 = a['x'] + 110, a['y'] + 60
            x2, y2 = b['x'] + 110, b['y']
            middle = (y1 + y2) / 2
            path = route.get('path', f'M{x1},{y1} V{middle} H{x2} V{y2}')
            edges.append(f'<path d="{html.escape(path, quote=True)}"/>')
            if route.get('label'):
                labels.append(
                    f'<text class="edge-label" x="{route["label_x"]}" y="{route["label_y"]}" '
                    f'text-anchor="middle">{html.escape(route["label"])}</text>'
                )
        cards = []
        for n in diagram['nodes']:
            # Wrap long labels without HTML/foreignObject dependencies.
            words = n['label'].split()
            rows, line = [], ''
            for word in words:
                if len(line + ' ' + word) > 26:
                    rows.append(line)
                    line = word
                else:
                    line = (line + ' ' + word).strip()
            rows.append(line)
            y = n['y'] + (27 if len(rows) > 1 else 35)
            text_rows = ''.join(
                f'<tspan x="{n["x"]+110}" y="{y+j*18}">{html.escape(text)}</tspan>'
                for j, text in enumerate(rows)
            )
            attrs = ''.join(
                f' data-{key}="{html.escape(str(n[key]), quote=True)}"'
                for key in ('source', 'line', 'description', 'section')
                if key in n
            )
            title = html.escape(n['label'], quote=True)
            cards.append(
                f'<a href="#module-{n["module"]}" data-component="{n["module"]}" '
                f'data-title="{title}"{attrs} aria-label="Explore {title}">'
                f'<rect x="{n["x"]}" y="{n["y"]}" width="220" height="60" rx="7"/>'
                f'<text text-anchor="middle">{text_rows}</text></a>'
            )
        return (
            f'<figure class="architecture-map"><div class="diagram-title"><span>{html.escape(diagram["title"])}</span><small>Interactive map</small></div><div class="diagram-scroll" tabindex="0" aria-label="Scrollable architecture diagram">'
            f'<svg viewBox="0 0 {diagram["width"]} {diagram["height"]}" role="group" aria-label="{html.escape(diagram["title"], quote=True)}">'
            f'<defs><marker id="{marker}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10Z" fill="#858b78"/></marker></defs>'
            f'<g class="connections" marker-end="url(#{marker})">{"".join(edges)}</g>{"".join(cards)}{"".join(labels)}</svg>'
            '</div><figcaption>Select a component to see its responsibility and implementation.<span class="diagram-hint">Swipe sideways to see the whole diagram.</span></figcaption></figure><div class="component-detail" hidden aria-live="polite"></div>'
        )

    def encounter(self, items, page):
        """Use the README's five stages as a keyboard-accessible encounter explorer."""
        connections = [
            [('gestures', 'Gesture requests'), ('mission', 'Robot mission'), ('navigation', 'Navigation')],
            [('audio', 'Speech'), ('dialogue', 'Dialogue'), ('knowledge', 'Knowledge retrieval')],
            [('consultation', 'Consultation'), ('enrollment', 'Enrollment')],
            [('mission', 'Robot mission'), ('audio', 'Reply confirmation')],
            [('perception', 'People and identity'), ('mission', 'Robot mission'), ('audio', 'Delivery')],
        ]
        if len(items) != len(connections):
            raise ValueError('Update encounter links when changing the README interaction stages')
        buttons, panels = [], []
        for index, (item, links) in enumerate(zip(items, connections)):
            match = re.fullmatch(r'\*\*(.+?)\.\*\*\s+(.+)', item)
            if not match:
                raise ValueError('Encounter stage needs a bold title followed by its explanation')
            title, description = match.groups()
            key, number = f'encounter-{index + 1}', f'{index + 1:02d}'
            selected, hidden = ('true', '') if index == 0 else ('false', ' hidden')
            buttons.append(
                f'<button type="button" role="tab" id="{key}-tab" aria-controls="{key}" '
                f'aria-selected="{selected}" tabindex="{0 if index == 0 else -1}">'
                f'<span class="stage-number">{number}</span><span>{html.escape(title)}</span>'
                '<span class="stage-arrow" aria-hidden="true">↗</span></button>'
            )
            panels.append(
                f'<div role="tabpanel" id="{key}" aria-labelledby="{key}-tab" tabindex="0"{hidden}>'
                f'<span class="eyebrow">Stage {number} / 05</span><h3>{html.escape(title)}</h3>'
                f'<p>{self.inline(description, page)}</p><div class="stage-links"><span>Follow the code</span>'
                + ''.join(f'<a href="#module-{module}">{html.escape(label)} ↗</a>' for module, label in links)
                + '</div></div>'
            )
        return (
            '<div class="encounter"><div class="encounter-steps" role="tablist" '
            'aria-label="Stages of a visitor interaction" aria-orientation="vertical">'
            + ''.join(buttons) + '</div><div class="encounter-content">' + ''.join(panels) + '</div></div>'
        )

    def directory(self, rows, page):
        """Keep Markdown tables on GitHub; give the offline directory a browsable index."""
        return '<div class="module-directory">' + ''.join(
            '<div class="module-row"><div class="module-row-copy"><div class="module-row-title">'
            + self.inline(row[0], page) + '</div><p>' + self.inline(row[1], page)
            + '</p></div><div class="module-row-source"><span>Source entry</span>'
            + self.inline(row[2], page) + '</div></div>' for row in rows
        ) + '</div>'

    def change_finder(self, rows, page):
        """Render goal-based edit paths from the GitHub development table."""
        choices = []
        for row in rows:
            if len(row) != 4:
                raise ValueError('Modification table must have four columns')
            guide = re.fullmatch(r'\[([^\]]+)\]\((#[^)]+)\)', row[3])
            if not guide:
                raise ValueError('Modification guide must link to a section on this page')
            target = page['id'] + '--' + guide[2][1:]
            choices.append(
                f'<a class="change-choice" href="#{html.escape(target, quote=True)}" '
                f'data-scope="{html.escape(row[1], quote=True)}">'
                f'<div><h3>{self.inline(row[0], page)}</h3><p><span>Start with</span> '
                f'{self.inline(row[2], page)}</p><small>{html.escape(guide[1])} '
                '<span aria-hidden="true">↗</span></small></div>'
                f'<span class="change-scope">{html.escape(row[1])}</span></a>'
            )
        scopes = sorted({row[1] for row in rows})
        return (
            '<div class="change-finder"><div class="change-tools"><label for="change-search">Find a change'
            '<input id="change-search" type="search" placeholder="Answer length, supervisor, distance…" autocomplete="off"></label>'
            '<label for="change-scope">Type<select id="change-scope"><option value="">All types</option>'
            + ''.join(f'<option>{html.escape(scope)}</option>' for scope in scopes)
            + '</select></label><button id="change-reset" type="button">Reset</button></div>'
            '<p id="change-count" role="status"></p><div class="change-choices">' + ''.join(choices)
            + '</div><p id="change-empty" hidden>No guide matches. Try a broader term or reset the filters.</p></div>'
        )

    def render(self, text, page):
        self.headings, self.heading_counts = [], {}
        lines, out, i, diagram_index, current_section = text.splitlines(), [], 0, 0, ''
        while i < len(lines):
            line = lines[i]
            if not line.strip() or line.startswith('# '):
                i += 1
                continue
            if line.startswith('```'):
                lang, block = line[3:].strip(), []
                i += 1
                while i < len(lines) and not lines[i].startswith('```'):
                    block.append(lines[i])
                    i += 1
                code = '\n'.join(block)
                if lang == 'mermaid':
                    out.append(self.diagram(code, page, diagram_index))
                    diagram_index += 1
                else:
                    out.append(
                        '<div class="codebox"><div class="codehead"><span>'
                        + html.escape(lang or 'text')
                        + '</span><button class="copy" type="button" aria-label="Copy code block">Copy</button></div><pre><code>'
                        + html.escape(code)
                        + '</code></pre></div>'
                    )
                i += 1
                continue
            heading = re.match(r'^(#{2,4}) (.+)', line)
            if heading:
                level, title = len(heading[1]), heading[2]
                base = slug(title)
                count = self.heading_counts.get(base, 0)
                self.heading_counts[base] = count + 1
                key = page['id'] + '--' + base + (f'-{count}' if count else '')
                out.append(
                    f'<h{level} id="{key}">{self.inline(title, page)}<a class="heading-link" href="#{key}" aria-label="Link to section">#</a></h{level}>'
                )
                if level == 2:
                    current_section = base
                    self.headings.append(dict(id=key, title=title))
                i += 1
                continue
            if line.startswith('|'):
                rows = []
                while i < len(lines) and lines[i].startswith('|'):
                    row = lines[i]
                    i += 1
                    if re.match(r'^\|[\s:|-]+\|$', row):
                        continue
                    rows.append([cell.strip() for cell in row.strip('|').split('|')])
                if page['id'] == 'development' and current_section == 'common-changes' and rows[0][0] == 'Desired change':
                    out.append(self.change_finder(rows[1:], page))
                    continue
                if page['id'] == 'modules' and rows[0][0] == 'Module':
                    out.append(self.directory(rows[1:], page))
                    continue
                if page['id'] == 'overview' and current_section == 'choose-a-starting-point':
                    out.append('<div class="reading-routes">' + ''.join(
                        f'<div class="reading-route"><span class="route-number">0{index + 1}</span>'
                        f'<p>{self.inline(row[0], page)}</p><h3>{self.inline(row[1], page)} <span aria-hidden="true">↗</span></h3>'
                        f'<p class="route-description">{self.inline(row[2], page)}</p></div>'
                        for index, row in enumerate(rows[1:])
                    ) + '</div>')
                    continue
                out.append(
                    '<div class="table-wrap"><table><thead><tr>'
                    + ''.join('<th>' + self.inline(c, page) + '</th>' for c in rows[0])
                    + '</tr></thead><tbody>'
                    + ''.join(
                        '<tr>'
                        + ''.join('<td>' + self.inline(c, page) + '</td>' for c in row)
                        + '</tr>'
                        for row in rows[1:]
                    )
                    + '</tbody></table></div>'
                )
                continue
            if re.match(r'^(?:\d+\. |[-*] )', line):
                ordered = bool(re.match(r'^\d+\.', line))
                tag, items = ('ol' if ordered else 'ul'), []
                while i < len(lines) and re.match(r'^(?:\d+\. |[-*] )', lines[i]):
                    items.append(re.sub(r'^(?:\d+\. |[-*] )', '', lines[i]))
                    i += 1
                if page['id'] == 'overview' and current_section == 'a-typical-visitor-interaction':
                    out.append(self.encounter(items, page))
                    continue
                out.append(
                    f'<{tag}>'
                    + ''.join('<li>' + self.inline(item, page) + '</li>' for item in items)
                    + f'</{tag}>'
                )
                continue
            paragraph = [line]
            i += 1
            while (
                i < len(lines)
                and lines[i].strip()
                and not re.match(r'^(?:#|\||```|\d+\. |[-*] )', lines[i])
            ):
                paragraph.append(lines[i])
                i += 1
            value = ' '.join(paragraph)
            cls = ' class="related-links"' if value.startswith(('[Architecture]', '**[Architecture]')) else ''
            out.append('<p' + cls + '>' + self.inline(value, page) + '</p>')
        return '\n'.join(out), list(self.headings)


def section_layout(body):
    """Give each Markdown H2 a stable reading surface without hiding its detail."""
    parts = re.split(r'(?=<h2 id=)', body)
    sections = ['<div class="page-intro">' + parts[0] + '</div>']
    for index, part in enumerate(parts[1:], 1):
        part = part.replace('<h2 ', f'<h2 data-number="{index:02d}" ', 1)
        sections.append('<section class="doc-section">' + part + '</section>')
    return ''.join(sections)


def page_header(page, heading, lead, module):
    """Presentation stays here; explanations remain in the GitHub Markdown pages."""
    meta = f'<div class="page-meta"><span>{html.escape(page["group"])}</span><code>{html.escape(page["path"])}</code></div>'
    if page['id'] == 'overview':
        demo_title = ('Watch the demonstration' if (ROOT / 'docs/assets/demo.mp4').is_file()
                      else 'Soon to be published')
        return (
            '<header class="project-hero">' + meta + '<div class="hero-layout"><div class="hero-copy">'
            '<h1 tabindex="-1"><span class="hero-prefix">Agentic Robotic</span> <span>Visitor</span> <span>Assistant</span></h1>'
            '<div class="standfirst">' + lead + '</div></div><aside class="project-brief" aria-label="Project at a glance">'
            f'<a class="demo-teaser" href="#demo-video" aria-label="Demonstration — {demo_title}">'
            f'<span class="teaser-index">Project demonstration</span><strong>{demo_title}</strong>'
            '<span class="teaser-description">A visitor conversation, from first question to supervisor response.</span>'
            '<span class="teaser-footer">View demonstration page <span aria-hidden="true">↗</span></span></a>'
            '<dl><div><dt>Platform</dt><dd>Go1 EDU · Jetson AGX Orin</dd></div>'
            '<div><dt>Runtime</dt><dd>ROS 2 Humble · Local models</dd></div>'
            '<div><dt>Application</dt><dd>Indoor visitor assistance</dd></div></dl></aside></div></header>'
            '<div class="outline-slot"></div>'
        )
    entry, jumps = '', ''
    if module:
        entry = (
            '<div class="entry-strip"><span>Start in the code</span><a href="#source?file='
            + quote(module['entry'], safe='') + '"><code>' + html.escape(module['entry'])
            + '</code><span aria-hidden="true">↗</span></a></div>'
        )
        targets = [(page['headings'][0]['id'], 'Design')]
        if module['id'] == 'dialogue':
            targets = [('dialogue-architecture', 'Architecture'),
                       ('module-dialogue--internal-architecture', 'Turn graph')]
        for anchor, label in [('use-this-module', 'Use'), ('modify-or-extend', 'Modify'), ('verify-a-change', 'Verify')]:
            target = page['id'] + '--' + anchor
            if any(h['id'] == target for h in page['headings']):
                targets.append((target, label))
        jumps = '<nav class="module-jumps" aria-label="Module sections">' + ''.join(
            f'<a href="#{key}">{label}</a>' for key, label in targets
        ) + '</nav>'
    if page['id'] == 'dialogue-architecture':
        jumps = '<nav class="module-jumps" aria-label="Dialogue architecture views">' + ''.join(
            f'<a href="#dialogue-architecture--{anchor}">{label}</a>'
            for anchor, label in [('turn-graph', 'Turn graph'),
                                  ('components-and-boundaries', 'Components'),
                                  ('evidence-path', 'Retrieval'),
                                  ('state-and-delivery', 'State & delivery')]
        ) + '</nav>'
    return (
        '<header class="document-header">' + meta + f'<h1 tabindex="-1">{html.escape(heading)}</h1>'
        '<div class="standfirst">' + lead + '</div>' + entry + '</header>'
        + jumps + '<div class="outline-slot"></div>'
    )


def main():
    modules = json.loads((ROOT / 'docs/modules.json').read_text())
    diagrams = json.loads((ROOT / 'docs/architecture.json').read_text())
    page_list = pages(ROOT, modules)
    sources = catalog()
    renderer = Renderer(ROOT, page_list, sources, diagrams, modules)
    sections = []
    for page_index, page in enumerate(page_list):
        body, page['headings'] = renderer.render((ROOT / page['path']).read_text(), page)
        lead, _, body = body.partition('</p>')
        lead += '</p>'
        extras = ''
        if page['id'] == 'demo-video':
            has_video = (ROOT / 'docs/assets/demo.mp4').is_file()
            video = (
                '<video id="demo-player" controls preload="metadata" hidden aria-label="Go1 project demonstration">'
                '<source src="assets/demo.mp4" type="video/mp4"></video>'
            ) if has_video else ''
            video_title = 'Video unavailable' if has_video else 'Soon to be published'
            extras = (
                '<div class="video-slot"><div id="video-placeholder" class="video-poster">'
                '<span class="poster-label">Go1 / Field demonstration</span>'
                f'<h2>{video_title}</h2><p>A demonstration of the visitor assistant, from a lab question '
                'to a confirmed supervisor response.</p><div class="poster-caption"><span>Agentic Robotic Visitor Assistant</span>'
                '<span>Go1 EDU · Jetson AGX Orin</span></div></div>' + video + '</div>'
            )
        heading = 'Agentic Robotic Visitor Assistant' if page['id'] == 'overview' else page['title']
        module = next((m for m in modules if page['id'] == 'module-' + m['id']), None)
        neighbors = []
        for offset, label in [(-1, 'Previous'), (1, 'Continue with')]:
            if 0 <= page_index + offset < len(page_list):
                neighbor = page_list[page_index + offset]
                neighbors.append(f'<a href="#{neighbor["id"]}"><small>{label}</small><span>{html.escape(neighbor["title"])} <b aria-hidden="true">↗</b></span></a>')
        trail = '<nav class="page-trail" aria-label="Related reading">' + ''.join(neighbors) + '</nav>'
        sections.append(
            f'<article class="page{" module-page" if module else ""}" id="{page["id"]}" hidden>'
            + page_header(page, heading, lead, module) + extras
            + f'<div class="prose">{section_layout(body)}</div>{trail}</article>'
        )
    nav = []
    for group in ('Project', 'Setup & operation', 'Code & development', 'Modules', 'Reference'):
        links = ''.join(
            f'<a href="#{p["id"]}" data-nav="{p["id"]}">{html.escape(p["title"])}</a>'
            for p in page_list
            if p['group'] == group
        )
        if group == 'Code & development':
            links += '<a href="#source" data-nav="source">Source explorer</a>'
        if group == 'Modules':
            nav.append(
                f'<details class="module-nav"><summary>Modules <span>{len(modules)}</span></summary>' + links + '</details>'
            )
        else:
            nav.append('<div class="nav-group"><p>' + group + '</p>' + links + '</div>')
    payload = json.dumps(
        dict(pages=page_list, modules=modules, sources=sources), ensure_ascii=False
    ).replace('<', '\\u003c')
    # The shipped guide is standalone: font files are embedded, never fetched remotely.
    font_css = (ROOT / 'docs/ui/fonts.css').read_text()
    font_css = re.sub(
        r'url\("\.\./assets/fonts/([^"/]+)"\)',
        lambda m: 'url("data:font/woff;base64,' + base64.b64encode(
            (ROOT / 'docs/assets/fonts' / m[1]).read_bytes()).decode('ascii') + '")',
        font_css,
    )
    values = dict(
        STYLE=font_css + (ROOT / 'docs/ui/style.css').read_text(),
        NAV='\n'.join(nav),
        PAGES='\n'.join(sections),
        DATA=payload,
        SCRIPT=(ROOT / 'docs/ui/app.js').read_text(),
    )
    template = (ROOT / 'docs/ui/template.html').read_text()
    # Single-pass substitution: embedded source can itself contain template tokens.
    output = re.sub(r'@@(STYLE|NAV|PAGES|DATA|SCRIPT)@@', lambda m: values[m[1]], template)
    (ROOT / 'docs/index.html').write_text(output)
    print(
        json.dumps(
            dict(
                pages=len(page_list),
                modules=len(modules),
                source_files=len(sources),
                bytes=len(output.encode()),
            )
        )
    )


if __name__ == '__main__':
    main()
