import ast
import io
import subprocess
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEXT = {".py", ".toml", ".yml", ".yaml", ".md", ".txt", ".cfg", ".ini", ".gitignore"}


def tracked():
    try:
        out = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    files = [ROOT / line for line in out.stdout.splitlines() if line]
    if not files:
        pytest.skip("no tracked files yet")
    return files


def text_files():
    return [p for p in tracked() if p.suffix in TEXT or p.name in TEXT]


def hash_outside_quotes(line):
    quote = None
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1].isspace()):
            return True
    return False


def test_text_files_are_ascii():
    bad = [p.name for p in text_files() if any(b > 127 for b in p.read_bytes())]
    assert bad == []


def test_python_has_no_comments_or_docstrings():
    bad = []
    for path in tracked():
        if path.suffix != ".py":
            continue
        source = path.read_text()
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        if any(t.type == tokenize.COMMENT for t in tokens):
            bad.append(f"{path.name}: comment")
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
                if ast.get_docstring(node) is not None:
                    bad.append(f"{path.name}: docstring")
    assert bad == []


def test_config_files_have_no_comments():
    bad = []
    for path in text_files():
        if path.suffix in {".toml", ".yml", ".yaml", ".cfg", ".ini"} or path.name == ".gitignore":
            for number, line in enumerate(path.read_text().splitlines(), start=1):
                if hash_outside_quotes(line):
                    bad.append(f"{path.name}:{number}")
    assert bad == []
