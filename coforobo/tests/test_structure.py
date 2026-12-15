"""Architecture guards for the coforobo package."""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

from coforobo import paths

PACKAGE = paths.ROOT / 'coforobo'
TREE = paths.ROOT / 'h2' / 'src' / 'coforobo_h2'

FORBIDDEN = {
    'control': {'env', 'scene', 'policy', 'perception', 'teacher', 'audit'},
    'scene': {'env', 'audit', 'teacher'},
    'perception': {'env', 'audit', 'teacher'},
    'policy': {'env', 'audit', 'teacher'},
    'rendering': {'audit', 'teacher'},
    'dataset': {'audit', 'teacher'},
}


def _module_name(path: Path) -> str:
    package = path.relative_to(paths.ROOT).with_suffix('').parts
    return '.'.join(package[:-1] if package[-1] == '__init__' else package)


def _top_level_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    found = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def _all_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def _package(module: str) -> str:
    parts = module.split('.')
    return parts[1] if len(parts) > 2 else 'root'


class Structure(unittest.TestCase):
    def test_core_never_imports_experiments(self):
        offenders = []
        for path in PACKAGE.rglob('*.py'):
            if '__pycache__' in path.parts:
                continue
            for module in _all_imports(path):
                if module == 'experiments' or module.startswith('experiments.'):
                    offenders.append((str(path.relative_to(paths.ROOT)), module))
        self.assertEqual(offenders, [])

    def test_layer_boundaries(self):
        offenders = []
        for path in PACKAGE.rglob('*.py'):
            if '__pycache__' in path.parts or 'tests' in path.parts:
                continue
            module = _module_name(path)
            if module.startswith('coforobo.'):
                pkg = module.split('.')[1]
            else:
                pkg = module
            allowed = FORBIDDEN.get(pkg, set())
            if not allowed:
                continue
            for target in _top_level_imports(path):
                if not target.startswith('coforobo.'):
                    continue
                target_pkg = _package(target)
                if target_pkg in allowed:
                    offenders.append((module, target))
        self.assertEqual(offenders, [])

    def test_no_top_level_import_cycles(self):
        modules = {}
        for path in PACKAGE.rglob('*.py'):
            if '__pycache__' in path.parts or 'tests' in path.parts:
                continue
            module = _module_name(path)
            modules[module] = {m for m in _top_level_imports(path) if m.startswith('coforobo')}

        cycles = []
        visited = set()
        stack = []

        def visit(node):
            visited.add(node)
            stack.append(node)
            for target in sorted(modules.get(node, ())):
                if target not in modules:
                    continue
                if target in stack:
                    cycles.append(stack[stack.index(target):] + [target])
                elif target not in visited:
                    visit(target)
            stack.pop()

        for node in sorted(modules):
            if node not in visited:
                visit(node)
        self.assertEqual(cycles, [])

    def test_paths_are_centralised(self):
        offenders = []
        for path in PACKAGE.rglob('*.py'):
            if '__pycache__' in path.parts or 'tests' in path.parts:
                continue
            text = path.read_text()
            for marker in ('parents[2]', 'parents[3]'):
                if marker in text and path.name != 'paths.py':
                    offenders.append((str(path.relative_to(paths.ROOT)), marker))
        self.assertEqual(offenders, [])

    def test_library_modules_have_no_cli(self):
        offenders = []
        for path in PACKAGE.rglob('*.py'):
            if ('__pycache__' in path.parts or 'tests' in path.parts
                    or 'scripts' in path.parts):
                continue
            if '__name__' in path.read_text() and '__main__' in path.read_text():
                offenders.append(str(path.relative_to(paths.ROOT)))
        self.assertEqual(offenders, [])

    def test_h2_is_robot_only(self):
        self.assertFalse((TREE / 'servo.py').exists())
        params = (TREE / 'params.py').read_text()
        self.assertNotIn('IMU_SENSOR', params)
        self.assertNotIn('ACTION_SCALE', params)
        self.assertFalse((paths.ROOT / 'experiments' / 'teacher').exists())


if __name__ == '__main__':
    unittest.main()
