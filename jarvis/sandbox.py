from __future__ import annotations

import ast
import shutil
import subprocess
import sys
import textwrap
import uuid
from dataclasses import dataclass
from pathlib import Path


SAFE_MODULES = {
    "collections",
    "datetime",
    "decimal",
    "fractions",
    "functools",
    "itertools",
    "json",
    "math",
    "random",
    "re",
    "statistics",
    "string",
}

BLOCKED_CALLS = {"eval", "exec", "compile", "open", "input", "__import__"}


@dataclass(slots=True)
class CodeRunResult:
    ok: bool
    stdout: str
    stderr: str
    returncode: int


class CodeSandbox:
    """Best-effort Python sandbox: AST gate, isolated temp cwd, timeout, no shell."""

    def __init__(self, timeout_seconds: int = 8, temp_root: Path | None = None) -> None:
        self.timeout_seconds = timeout_seconds
        self.temp_root = temp_root.expanduser().resolve(strict=False) if temp_root else None

    def run_python(self, code: str) -> CodeRunResult:
        validation_error = self.validate_python(code)
        if validation_error:
            return CodeRunResult(False, "", validation_error, 2)

        tmp_path = self._make_temp_dir()
        try:
            snippet = tmp_path / "snippet.py"
            runner = tmp_path / "runner.py"
            snippet.write_text(code, encoding="utf-8")
            runner.write_text(self._runner_source(), encoding="utf-8")
            try:
                completed = subprocess.run(
                    [sys.executable, str(runner), str(snippet)],
                    cwd=tmp_path,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    shell=False,
                )
            except subprocess.TimeoutExpired as exc:
                stdout = exc.stdout or ""
                stderr = (exc.stderr or "") + f"\nTimed out after {self.timeout_seconds}s."
                return CodeRunResult(False, stdout, stderr.strip(), 124)
        finally:
            shutil.rmtree(tmp_path, ignore_errors=True)

        return CodeRunResult(
            ok=completed.returncode == 0,
            stdout=completed.stdout.strip(),
            stderr=completed.stderr.strip(),
            returncode=completed.returncode,
        )

    def _make_temp_dir(self) -> Path:
        root = self.temp_root or (Path.cwd() / "jarvis_sandbox")
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"jarvis_code_{uuid.uuid4().hex}"
        path.mkdir()
        return path

    @classmethod
    def validate_python(cls, code: str) -> str | None:
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return f"Python syntax error: {exc}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if root not in SAFE_MODULES:
                        return f"Import '{alias.name}' is not allowed in the sandbox."
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".", 1)[0]
                if root not in SAFE_MODULES:
                    return f"Import from '{node.module}' is not allowed in the sandbox."
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in BLOCKED_CALLS:
                    return f"Call to '{node.func.id}' is not allowed in the sandbox."
            elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                return "Dunder attribute access is not allowed in the sandbox."
            elif isinstance(node, ast.Name) and node.id.startswith("__"):
                return "Dunder names are not allowed in the sandbox."
        return None

    @staticmethod
    def _runner_source() -> str:
        safe_modules = repr(sorted(SAFE_MODULES))
        return textwrap.dedent(
            f"""
            import ast
            import pathlib
            import sys

            SAFE_MODULES = set({safe_modules})
            BLOCKED_CALLS = {repr(sorted(BLOCKED_CALLS))}

            def validate(code):
                tree = ast.parse(code)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            root = alias.name.split(".", 1)[0]
                            if root not in SAFE_MODULES:
                                raise RuntimeError(f"Import '{{alias.name}}' is not allowed in the sandbox.")
                    elif isinstance(node, ast.ImportFrom):
                        root = (node.module or "").split(".", 1)[0]
                        if root not in SAFE_MODULES:
                            raise RuntimeError(f"Import from '{{node.module}}' is not allowed in the sandbox.")
                    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                        if node.func.id in BLOCKED_CALLS:
                            raise RuntimeError(f"Call to '{{node.func.id}}' is not allowed in the sandbox.")
                    elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                        raise RuntimeError("Dunder attribute access is not allowed in the sandbox.")
                    elif isinstance(node, ast.Name) and node.id.startswith("__"):
                        raise RuntimeError("Dunder names are not allowed in the sandbox.")
                return tree

            def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
                root = name.split(".", 1)[0]
                if root not in SAFE_MODULES:
                    raise ImportError(f"Import '{{name}}' is not allowed in the sandbox.")
                return __import__(name, globals, locals, fromlist, level)

            SAFE_BUILTINS = {{
                "__import__": safe_import,
                "abs": abs,
                "all": all,
                "any": any,
                "bool": bool,
                "dict": dict,
                "enumerate": enumerate,
                "Exception": Exception,
                "float": float,
                "int": int,
                "isinstance": isinstance,
                "len": len,
                "list": list,
                "max": max,
                "min": min,
                "pow": pow,
                "print": print,
                "range": range,
                "repr": repr,
                "reversed": reversed,
                "round": round,
                "set": set,
                "sorted": sorted,
                "str": str,
                "sum": sum,
                "tuple": tuple,
                "ValueError": ValueError,
            }}

            code_path = pathlib.Path(sys.argv[1])
            code = code_path.read_text(encoding="utf-8")
            tree = validate(code)
            globals_dict = {{"__builtins__": SAFE_BUILTINS, "__name__": "__sandbox__"}}
            exec(compile(tree, "<jarvis-sandbox>", "exec"), globals_dict, globals_dict)
            """
        ).strip()
