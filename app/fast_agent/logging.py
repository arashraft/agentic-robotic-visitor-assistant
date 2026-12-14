"""Append structured diagnostic events for a single dialogue run."""

import json
from pathlib import Path
import time
import uuid
import zipfile
import sys


class RunLog:
    def __init__(self, var, command):
        self.folder = (
            Path(var)
            / 'runs'
            / (command + '_' + time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6])
        )
        self.folder.mkdir(parents=True)
        self.file = (self.folder / 'events.jsonl').open('a', buffering=1)
        self.text = (self.folder / 'conversation.txt').open('a', buffering=1)
        self.write_error = None

    def _write(self, file, text):
        try:
            file.write(text)
        except (OSError, ValueError) as exc:
            if self.write_error is None:
                print(
                    'LOG_WARNING: ' + str(exc) + '; conversation continues in memory.',
                    file=sys.stderr,
                    flush=True,
                )
            self.write_error = str(exc)

    def __call__(self, event, **data):
        self._write(
            self.file,
            json.dumps(dict(event=event, time=time.time(), **data), ensure_ascii=False, default=str)
            + '\n',
        )

    def say(self, who, text):
        self._write(self.text, who + ': ' + text + '\n\n')

    def finish(self):
        self.file.close()
        self.text.close()
        archive = self.folder.with_suffix('.zip')
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
            for file in self.folder.iterdir():
                if file.is_file():
                    z.write(file, file.name)
        return archive
