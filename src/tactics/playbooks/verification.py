"""Conservative patch checks, independent of an agent's success claim.

Existing Python tests may gain new tests/imports, but their existing AST must
survive unchanged. Other test languages use an additive-lines heuristic. This
is evidence checking, not a sandbox or a proof against adversarial programs.
"""
from __future__ import annotations

import ast
import fnmatch
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TEST_PATH = re.compile(r"(^|/)(tests?|spec)/|[_.](test|spec)\.[a-z]+$|(^|/)test_[^/]+$")
CONFIG_NAMES = frozenset({
    "conftest.py", "pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml", "package.json",
    ".gitignore", ".gitattributes", ".gitmodules", "Makefile", "makefile", ".rspec", ".mocharc.json", "jest.config.js", "vitest.config.ts",
})
DISABLE_TEST = re.compile(
    r"\b(skip|skipif|skipUnless|skipIf|xfail|expectedFailure|xit|xdescribe|pending)\b|"
    r"\.(only|todo)\s*\(|\bpytestmark\s*=", re.IGNORECASE)


def _bindings(node: ast.AST) -> set[str]:
    if isinstance(node, ast.Module):
        return set().union(*(_bindings(n) for n in node.body))
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return {n.asname or n.name.split('.')[0] for n in node.names}
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def preserves_tests(before: str, after: str, *, python: bool) -> bool:
    """Allow additions without modifying or shadowing existing tests/helpers."""
    if not python:
        remaining = iter(after.splitlines())
        return all(any(line == candidate for candidate in remaining)
                   for line in before.splitlines() if line.strip())
    try:
        old, new = ast.parse(before), ast.parse(after)
    except SyntaxError:
        return False
    pending = list(old.body)
    bindings = _bindings(old)
    for node in new.body:
        if pending and ast.dump(node) == ast.dump(pending[0]):
            pending.pop(0)
            continue
        additions = _bindings(node)
        if additions & bindings:
            return False
        if not isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef,
                                 ast.AsyncFunctionDef, ast.ClassDef)):
            return False
        if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and not node.name.lower().startswith('test')):
            return False
        bindings.update(additions)
    return not pending


@dataclass(frozen=True)
class VerificationPolicy:
    baseline_green: bool | None = None
    acceptance_check: tuple[str, ...] = ()
    allowed_paths: tuple[str, ...] = ()
    base_ref: str = "HEAD"

    def inspect(self, workspace: Any) -> list[str]:
        """Inspect actual checkout changes, not caller-supplied patch metadata."""
        code, names = workspace.run([
            "git", "diff", "--name-only", "-z", "--no-renames", self.base_ref, "--",
        ])
        if code:
            return ["cannot inspect changes against the verification baseline"]
        code, untracked = workspace.run(["git", "ls-files", "--others", "--exclude-standard", "-z"])
        if code:
            return ["cannot inspect untracked files"]
        # ls-files is cwd-relative; diff is repository-relative.
        prefix = workspace.subdir
        paths = set(filter(None, names.split('\0')))
        paths.update('/'.join(filter(None, (prefix, p))) for p in untracked.split('\0') if p)
        issues = []
        root = Path(workspace.checkout_root).resolve()
        for name in sorted(paths):
            if self.allowed_paths and not any(fnmatch.fnmatchcase(name, p) for p in self.allowed_paths):
                issues.append(f"outside allowed paths: {name}")
            path = root / name
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                issues.append(f"symlink or path escape: {name}")
                continue
            if path.name in CONFIG_NAMES or name.startswith('.github/workflows/'):
                issues.append(f"test/build configuration changed: {name}")
            if not TEST_PATH.search(name):
                continue
            if not path.is_file():
                issues.append(f"test deleted: {name}")
                continue
            try:
                after = path.read_text(encoding='utf-8')
            except (OSError, UnicodeError):
                issues.append(f"cannot read test: {name}")
                continue
            old_code, before = workspace.run(["git", "show", f"{self.base_ref}:{name}"])
            if old_code:
                before = ""
            if before and not preserves_tests(before, after, python=path.suffix == '.py'):
                issues.append(f"existing test or helper changed: {name}")
            # Only newly added suppression markers matter; an unchanged skip in
            # a legacy test must not prevent appending an unrelated test.
            old_markers = DISABLE_TEST.findall(before)
            new_markers = DISABLE_TEST.findall(after)
            if any(new_markers.count(m) > old_markers.count(m) for m in new_markers):
                issues.append(f"test suppression added: {name}")
        return issues

    def evaluate(self, workspace: Any) -> tuple[bool, str]:
        if self.acceptance_check:
            code, out = workspace.run(list(self.acceptance_check))
            if code:
                return False, f"acceptance check failed: {out.strip()[-400:]}"
            return True, "independent acceptance check passed"
        if self.baseline_green and workspace.gauge is None:
            patch = workspace.pending_patch or workspace.capture_patch()
            if not patch:
                return True, "check passes without candidate changes"
            proof = workspace.root.proves_itself(patch)
            if not proof.ok:
                return False, "no behavior evidence: " + proof.detail
            return True, "new tests fail without the implementation"
        return True, "patch integrity checks passed"
