"""Shared text preparation for microphone turns and spoken output.

This module has no conversation policy. normalize_question standardizes lab
acronyms; speech_chunks splits text at sentence/word boundaries for playback.
"""

import re


def normalize_question(text):
    # Only exact spelled acronyms; preserve raw ASR separately. No guessed names.
    for letters, canonical in (
        ('c a a g m m', 'CAA-GMM'),
        ('c a g m m', 'CA-GMM'),
        ('c v 2 x', 'C-V2X'),
        ('t m r r', 'TMRR'),
        ('t c b s', 'TCBS'),
        ('a f s c o d', 'AFS-COD'),
        ('f s c o d', 'FS-COD'),
    ):
        pattern = r'\b' + r'[\s.\-]+'.join(letters.split()) + r'\b'
        text = re.sub(pattern, canonical, text, flags=re.I)
    return text.strip()


def speech_chunks(text, limit=1100):
    """Keep all selected facts while respecting the enrollment Piper text limit."""
    if not isinstance(text, str) or not text.strip() or len(text) > 4000:
        raise ValueError('Invalid answer speech length')
    # Typography only: do not rewrite facts, numbers or speaker identity.
    text = (
        text.replace('–', ' to ')
        .replace('≤', ' less than or equal to ')
        .replace('≥', ' greater than or equal to ')
    )
    parts = []
    while len(text) > limit:
        split = max(text.rfind('. ', 0, limit), text.rfind('; ', 0, limit))
        if split < limit // 3:
            split = text.rfind(' ', 0, limit)
        if split <= 0:
            split = limit - 1
        parts.append(text[: split + 1].strip())
        text = text[split + 1 :].strip()
    if text:
        parts.append(text)
    return parts
