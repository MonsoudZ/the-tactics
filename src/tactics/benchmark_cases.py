"""Versioned starter tasks and evaluator-owned checks for the agent benchmark."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    name: str
    kind: str
    task: str
    source: str
    public_tests: str
    solution: str
    acceptance: str
    regression: str


CASES = (
    Case(
        name="slug-whitespace", kind="bugfix",
        task="Fix slug() so runs of whitespace collapse into one hyphen. Preserve lowercase "
             "conversion and empty-input behavior, including tabs and newlines.",
        source='def slug(text):\n    return text.strip().lower().replace(" ", "-")\n',
        public_tests='''import unittest
from app import slug
class SlugTests(unittest.TestCase):
    def test_spaces(self):
        self.assertEqual(slug("Hello  World"), "hello-world")
    def test_single(self):
        self.assertEqual(slug("Hello"), "hello")
''',
        solution='def slug(text):\n    return "-".join(text.lower().split())\n',
        acceptance='''assert app.slug("  Hello\\t\\nWORLD  ") == "hello-world"
assert app.slug("a   b    c") == "a-b-c"
assert app.slug("\\t\\n") == ""
''',
        regression='''assert app.slug("Hello World") == "hello-world"
assert app.slug("") == ""
assert app.slug("  Café  ") == "café"
''',
    ),
    Case(
        name="stable-unique", kind="feature",
        task="Implement unique(values): remove equality-based duplicates while preserving first "
             "occurrence order. Support generators and unhashable values such as dictionaries. "
             "Do not mutate the input.",
        source='def unique(values):\n    return list(values)\n',
        public_tests='''import unittest
from app import unique
class UniqueTests(unittest.TestCase):
    def test_distinct(self):
        self.assertEqual(unique([1, 2, 3]), [1, 2, 3])
    def test_empty(self):
        self.assertEqual(unique([]), [])
''',
        solution='''def unique(values):
    result = []
    for value in values:
        if value not in result:
            result.append(value)
    return result
''',
        acceptance='''values = [{"x": 1}, {"x": 1}, {"x": 2}]
assert app.unique(values) == [{"x": 1}, {"x": 2}]
assert len(values) == 3
assert app.unique(x for x in [3, 1, 3, 2, 1]) == [3, 1, 2]
assert app.unique([None, None, False, 0]) == [None, False]
lists = [[1], [1], [2]]
assert app.unique(lists) == [[1], [2]]
assert lists == [[1], [1], [2]]
sets = [{1}, {1}, {2}]
assert app.unique(sets) == [{1}, {2}]
assert sets == [{1}, {1}, {2}]
assert app.unique(iter([frozenset({1}), {1}, [1], [1], "a", "a"])) == [frozenset({1}), [1], "a"]
''',
        regression='''assert app.unique([]) == []
assert app.unique([1, 2, 3]) == [1, 2, 3]
assert app.unique(iter(["a", "b"])) == ["a", "b"]
''',
    ),
    Case(
        name="shared-name-validation", kind="refactor",
        task="Extract the duplicated name normalization and empty-name validation from "
             "format_user and format_team into one _clean_name(name) helper. Both formatters "
             "must call it directly and retain all existing behavior.",
        source='''def format_user(name):
    cleaned = name.strip().lower()
    if not cleaned:
        raise ValueError("empty name")
    return "user:" + cleaned


def format_team(name):
    cleaned = name.strip().lower()
    if not cleaned:
        raise ValueError("empty name")
    return "team:" + cleaned
''',
        public_tests='''import unittest
from app import format_user, format_team
class FormatTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual(format_user(" Ada "), "user:ada")
        self.assertEqual(format_team(" Core "), "team:core")
    def test_empty(self):
        with self.assertRaises(ValueError):
            format_user(" ")
''',
        solution='''def _clean_name(name):
    cleaned = name.strip().lower()
    if not cleaned:
        raise ValueError("empty name")
    return cleaned


def format_user(name):
    return "user:" + _clean_name(name)


def format_team(name):
    return "team:" + _clean_name(name)
''',
        acceptance='''import ast
from pathlib import Path
tree = ast.parse(Path("app.py").read_text())
functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
assert "_clean_name" in functions
for name in ("format_user", "format_team"):
    assert any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
               and n.func.id == "_clean_name" for n in ast.walk(functions[name]))
assert sum(isinstance(n, ast.Attribute) and n.attr == "strip" for n in ast.walk(tree)) == 1
assert app._clean_name(" ADA ") == "ada"
''',
        regression='''for function, prefix in ((app.format_user, "user:"), (app.format_team, "team:")):
    assert function(" MiXeD ") == prefix + "mixed"
    assert function("Café") == prefix + "café"
    for value in ("", " ", "\\t\\n"):
        try:
            function(value)
        except ValueError as error:
            assert str(error) == "empty name"
        else:
            raise AssertionError("empty names must be rejected")
''',
    ),
)
