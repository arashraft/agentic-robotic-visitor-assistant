#!/usr/bin/env python3
"""Build a navigable file reference from project modules and actual source definitions."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def module_for(path, modules):
    matches = [
        (len(prefix), module['id'])
        for module in modules
        for prefix in module['paths']
        if path.startswith(prefix)
    ]
    if matches:
        return max(matches)[1]
    if path.startswith('shared_audio/'):
        return 'audio'
    if path.startswith('native/visitor_assistant_demo/'):
        return 'mission'
    if path.startswith('app/fast_agent/'):
        return 'dialogue'
    return 'setup'


def catalog(root=ROOT):
    modules = json.loads((root / 'docs/modules.json').read_text())
    result = []
    for folder in (
        'app',
        'native',
        'shared_audio',
        'scripts',
        'requirements',
        'examples',
        'config/model-assets',
    ):
        for path in sorted((root / folder).rglob('*')):
            if not path.is_file() or {'tests', 'test', 'vendor', '__pycache__'}.intersection(
                path.parts
            ):
                continue
            if path.suffix not in (
                '.py',
                '.sh',
                '.ps1',
                '.cpp',
                '.hpp',
                '.yaml',
                '.yml',
                '.json',
                '.txt',
                '.md',
            ):
                continue
            rel = path.relative_to(root).as_posix()
            if path.name in (
                'source-checksums.json',
                'tokenizer.json',
                'tokenizer_config.json',
                'special_tokens_map.json',
                'vocab.txt',
            ):
                continue
            if path.suffix == '.md' and not rel.startswith(('app/knowledge/', 'examples/')):
                continue
            source = path.read_bytes().decode('utf-8')
            definitions = []
            description = ''
            if path.suffix == '.py':
                tree = ast.parse(source)
                description = ast.get_docstring(tree) or ''
                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        definitions.append(
                            {
                                'name': node.name,
                                'line': node.lineno,
                                'description': ast.get_docstring(node) or '',
                            }
                        )
                        if isinstance(node, ast.ClassDef):
                            for method in node.body:
                                if isinstance(
                                    method, (ast.FunctionDef, ast.AsyncFunctionDef)
                                ) and not method.name.startswith('_'):
                                    definitions.append(
                                        {
                                            'name': node.name + '.' + method.name,
                                            'line': method.lineno,
                                            'description': ast.get_docstring(method) or '',
                                        }
                                    )
            if not description:
                comments = [
                    line.lstrip('#/ ').strip()
                    for line in source.splitlines()[:15]
                    if line.startswith(('# ', '// '))
                ]
                description = (
                    ' '.join(comments)
                    or 'Configuration or support file; see the linked project module.'
                )
            module = module_for(rel, modules)
            title = next(item['title'] for item in modules if item['id'] == module)
            result.append(
                dict(
                    path=rel,
                    title=path.name,
                    group=title,
                    detail=description.splitlines()[0],
                    symbols=[n['name'] for n in definitions],
                    definitions=definitions,
                    module=module,
                    source=source,
                )
            )
    return result


def main():
    entries = catalog()
    modules = json.loads((ROOT / 'docs/modules.json').read_text())
    lines = [
        '# File-by-file reference',
        '',
        'Browse runtime code, configuration and support tools by module. '
        'Each entry links to its source; the interactive guide also provides a searchable source explorer. '
        'Tests are separate under app/tests, native/tests and native/supervisor_enrollment/tests. '
        'Third-party hand-model code remains under native/visitor_assistant_demo/vendor with its notices.',
        '',
    ]
    for module in modules:
        lines += [
            '## ' + module['title'],
            '',
            '[Module documentation](modules/' + module['id'] + '.md)',
            '',
            '| File | Purpose | Start with |',
            '| --- | --- | --- |',
        ]
        for entry in entries:
            if entry['module'] != module['id']:
                continue
            symbols = (
                ', '.join('`' + n + '`' for n in entry['symbols'][:5])
                or 'Entry point / declarations'
            )
            lines.append(
                '| ['
                + entry['path']
                + '](../'
                + entry['path']
                + ') | '
                + entry['detail'].replace('|', '/')
                + ' | '
                + symbols
                + ' |'
            )
        lines.append('')
    (ROOT / 'docs/file-reference.md').write_text('\n'.join(lines))
    print('Indexed', len(entries), 'owned source files')


if __name__ == '__main__':
    main()
