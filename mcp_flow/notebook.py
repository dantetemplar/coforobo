"""One lazy Python session per bare MCP run. No host eval, pickle or writable mounts."""
import base64
import json
import os
import select
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from .compute import sandbox

WORKER = Path(__file__).with_name('notebook_worker.py')
TIMEOUT = 60
MAX_REPLY = 32 * 1024**2


class Notebook:
    def __init__(self):
        self.worker = None
        self.tmp = None
        self.cell = 0

    def close(self):
        if self.worker is not None:
            self.worker.kill()
            self.worker.wait()
            self.worker.stdin.close()
            self.worker.stdout.close()
            self.worker = None
        if self.tmp is not None:
            self.tmp.cleanup()
            self.tmp = None
        self.cell = 0

    def _start(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='h2-notebook-')
        try:
            cmd = sandbox(self.tmp.name, notebook=True)
            self.worker = subprocess.Popen([*cmd, WORKER.read_text()], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, env={'PATH': '/usr/bin:/bin'})
        except Exception:
            self.close()
            raise

    def _exchange(self):
        # The worker reads the current read-only input on each newline. Bound even
        # partial replies (a crashed or wedged interpreter must not stall MuJoCo).
        self.worker.stdin.write(b'\n')
        self.worker.stdin.flush()
        end = time.monotonic() + TIMEOUT
        buf = bytearray()
        fd = self.worker.stdout.fileno()
        while not buf.endswith(b'\n'):
            remaining = end - time.monotonic()
            if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
                raise TimeoutError(f'cell exceeded {TIMEOUT} s')
            chunk = os.read(fd, 65536)
            if not chunk:
                raise BrokenPipeError('Python worker stopped')
            buf.extend(chunk)
            if len(buf) > MAX_REPLY:
                raise ValueError('oversized notebook reply')
        try:
            return json.loads(buf)
        except (ValueError, UnicodeError) as exc:
            raise ValueError(buf[:512].decode(errors='replace')) from exc

    def execute(self, code, obs, rgb, stereo, depth, valid, *, reset=False):
        if reset:
            self.close()
        if self.worker is None:
            self._start()
        folder = Path(self.tmp.name)
        np.savez(folder/'frame.npz', rgb=rgb, stereo=stereo, depth=depth, valid=valid, allow_pickle=False)
        self.cell += 1
        request = dict(code=code, obs=obs, cell=self.cell)
        (folder/'cell.json').write_text(json.dumps(request, allow_nan=False))
        try:
            reply = self._exchange()
            # Treat the worker as untrusted: plain text and RGB bytes only, no
            # paths, deserialization hooks, or worker-provided MCP state fields.
            output, error = reply['stdout'], reply['error']
            if not isinstance(output, str) or not (error is None or isinstance(error, str)):
                raise ValueError('invalid notebook output')
            images = []
            for h, w, data in reply['images']:
                if not (0 < h <= 8192 and 0 < w <= 8192):
                    raise ValueError('invalid image dimensions')
                pixels = base64.b64decode(data, validate=True)
                images.append(np.frombuffer(pixels, np.uint8).reshape(h, w, 3))
        except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
            self.close()
            raise ValueError(f'Python session reset: {exc}') from exc
        info = dict(cell=self.cell, stdout=output, images_returned=len(images))
        if error:
            info['error'] = error
        return info, images
