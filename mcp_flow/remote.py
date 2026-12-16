"""Start a local Pi agent against a remote streamable-HTTP H2 MCP server."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from .bare import MODEL, TASK
from .launch import index_calls


def launch(folder: Path, url: str, *, timeout: int = 600, seed: int | None = None,
           model: str = MODEL, check: bool = False) -> None:
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    (folder / '.pi').mkdir()
    mcp_config = {
        'mcpServers': {
            'h2': {
                'url': url,
                'type': 'http',
                'timeout': timeout,
                'exposure': 'direct',
                'description': 'Remote bare H2 coffee simulator on Modal (external views, physics oracle, act/undo/restart, Python compute).',
            }
        }
    }
    (folder / '.pi' / 'mcp.json').write_text(json.dumps(mcp_config, indent=2), encoding='utf-8')
    (folder / 'request.json').write_text(json.dumps({
        'url': url, 'seed': seed, 'model': model, 'scope': 'mcp-bare-remote',
        'privileged': 'oracle-pose-1', 'check': check,
    }, indent=2), encoding='utf-8')
    (folder / 'task.md').write_text(TASK, encoding='utf-8')
    if check:
        subprocess.run(['pi', 'mcp', 'list'], cwd=folder, check=True,
                       env=dict(os.environ, PI_CODING_AGENT_DIR=str(folder / '.pi'), PI_OFFLINE='1'))
        return
    cmd = ['pi', '--approve', '--no-extensions', '-e', 'builtin:mcp', '--no-skills', '--no-context-files',
           '--no-prompt-templates', '--tools', 'mcp__h2__*', '--session-dir', str(folder / 'sessions'),
           '--system-prompt', 'Operate one remote simulated H2 using only h2 MCP tools. No parallel actions.',
           '--model', model, '--thinking', 'low', '-p', TASK]
    discovery = Path.home() / '.pi/agent/extensions/router-autodiscovery.ts'
    if discovery.is_file():
        cmd[2:2] = ['-e', str(discovery)]
    try:
        subprocess.run(cmd, cwd=folder, check=True, timeout=2400)
    finally:
        index_calls(folder)
    note = folder / 'note.json'
    if not note.exists():
        raise ValueError('Pi session incomplete: remote agent did not call finish/report')
    print(json.dumps(json.loads(note.read_text())['result'], indent=2, ensure_ascii=False, default=str))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('url')
    p.add_argument('--seed', type=int)
    p.add_argument('--model', default=MODEL)
    p.add_argument('--timeout', type=int, default=600)
    p.add_argument('--check', action='store_true')
    a = p.parse_args()
    launch(a.folder, a.url, timeout=a.timeout, seed=a.seed, model=a.model, check=a.check)


if __name__ == '__main__':
    main()
