#!/usr/bin/env python3
"""Validate the real Markdown corpus or inspect lexical evidence without a model.

This inspection tool uses the application parser/retriever. For GPU vectors
use the actual deployed app's `bash run.sh index`, documented in docs/knowledge-base.md.
"""
import argparse
import json
import sys
from pathlib import Path
from common import REPO

sys.path.insert(0, str(REPO / 'app'))
from fast_agent.knowledge import Knowledge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['validate', 'search'])
    parser.add_argument('--app', type=Path, default=REPO / 'app')
    parser.add_argument('--query')
    args = parser.parse_args()
    kb = Knowledge(args.app)
    if args.command == 'search':
        if not args.query:
            parser.error('search needs --query')
        rows = [
            dict(kb.corpus.rows[i].ref(), text=kb.corpus.rows[i].text)
            for i in kb.corpus.lexical(args.query, 5)
        ]
        print(json.dumps({'mode': 'LEXICAL_TEST_ONLY', 'results': rows}, indent=2))
    else:
        print(
            json.dumps(
                {
                    'valid': True,
                    'documents': kb.corpus.documents,
                    'passages': len(kb.corpus.rows),
                    'corpus_sha256': kb.corpus.version,
                    'supervisors': list(kb.people),
                    'required_organization_id': kb.organization,
                },
                indent=2,
            )
        )


if __name__ == '__main__':
    main()
