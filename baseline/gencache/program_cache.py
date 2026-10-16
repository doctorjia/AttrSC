"""Program generation, validation, and execution for the GenCache baseline.

GenCache does not cache complete responses.  It learns a reusable Python
program from prompt/response exemplars, validates the program on those
exemplars with a second LLM, and executes the accepted program on later
prompts.  This module implements those three responsibilities without tying
the baseline to a particular model provider.
"""

from __future__ import annotations

import ast
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any, Sequence

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class GenCacheExample:
    """One prompt/response exemplar used to synthesize a cache program."""

    prompt: str
    response: str


@dataclass(frozen=True)
class LLMCallUsage:
    """Provider-independent token accounting for one baseline LLM call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass(frozen=True)
class GeneratedSource:
    """Clean Python source returned by CodeGenLLM."""

    source: str
    usage: LLMCallUsage = field(default_factory=LLMCallUsage)


@dataclass(frozen=True)
class ValidationResult:
    """ValidLLM's per-example judgments and reflection feedback."""

    valid: tuple[int, ...]
    reason: str
    usage: LLMCallUsage = field(default_factory=LLMCallUsage)

    @property
    def score(self) -> float:
        return sum(self.valid) / len(self.valid) if self.valid else 0.0


@dataclass(frozen=True)
class ProgramExecutionResult:
    """Result of executing generated Python in the local subprocess guard."""

    ok: bool
    output: str = ""
    error: str = ""


@dataclass(frozen=True)
class GenCacheProgram:
    """A validated reusable cache program and its prompt-structure guard."""

    program_source: str
    guard_source: str
    validation_score: float
    exemplar_count: int
    generation_attempts: int
    bootstrap: bool = False


_CODEGEN_SYSTEM = """You are CodeGenLLM in the GenCache system. Infer a reusable,
general pattern from structurally similar prompt/response exemplars and emit
only complete Python source. Do not include Markdown fences or explanations."""

_VALID_SYSTEM = """You are ValidLLM in the GenCache system. Compare each
program-generated response with its ground-truth response for content,
structure, and output format. Respond only with the requested JSON object."""


def _format_examples(examples: Sequence[GenCacheExample]) -> str:
    blocks = []
    for index, example in enumerate(examples, start=1):
        blocks.append(
            f"Example {index}\n"
            f"PROMPT:\n{example.prompt}\n"
            f"GROUND-TRUTH RESPONSE:\n{example.response}"
        )
    return "\n\n====================\n\n".join(blocks)


def _format_prompt_examples(examples: Sequence[GenCacheExample]) -> str:
    """Format only prompts for guard synthesis.

    A guard decides whether a request belongs to the prompt family; including
    potentially very long responses wastes context and made local code models
    prone to truncated Python output.
    """
    return "\n\n====================\n\n".join(
        f"Example {index}\nPROMPT:\n{example.prompt}"
        for index, example in enumerate(examples, start=1)
    )


def _response_text_and_usage(response: Any) -> tuple[str, LLMCallUsage]:
    text = getattr(response, "text", response)
    if not isinstance(text, str):
        raise TypeError("LLM response must be a string or expose a string .text")
    raw_usage = getattr(response, "usage", None) or {}
    return text, LLMCallUsage(
        prompt_tokens=int(raw_usage.get("prompt_tokens", 0) or 0),
        completion_tokens=int(raw_usage.get("completion_tokens", 0) or 0),
    )


def extract_python_source(text: str) -> str:
    """Remove a Markdown fence while preserving the generated source exactly."""
    stripped = text.strip()
    fenced = re.search(r"```(?:python)?\s*\n(.*?)```", stripped, flags=re.DOTALL | re.IGNORECASE)
    source = fenced.group(1).strip() if fenced else stripped
    if not source:
        raise ValueError("CodeGenLLM returned empty Python source")
    try:
        ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(f"CodeGenLLM returned invalid Python: {exc.msg}") from exc
    return source


def _extract_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    fenced = re.search(r"```(?:json)?\s*\n(.*?)```", stripped, flags=re.DOTALL | re.IGNORECASE)
    candidate = fenced.group(1).strip() if fenced else stripped
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start < 0 or end < start:
        raise ValueError("ValidLLM did not return a JSON object")
    value = json.loads(candidate[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("ValidLLM response must be a JSON object")
    return value


class CodeGenLLM:
    """Provider-independent implementation of GenCache's CodeGenLLM role."""

    def __init__(self, llm: Any) -> None:
        self.llm = llm
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def _generate(self, prompt: str) -> GeneratedSource:
        response = self.llm.generate(prompt, system=_CODEGEN_SYSTEM, temperature=0.0)
        text, usage = _response_text_and_usage(response)
        self.calls += 1
        self.prompt_tokens += usage.prompt_tokens
        self.completion_tokens += usage.completion_tokens
        source = extract_python_source(text)
        return GeneratedSource(source=source, usage=usage)

    def generate_guard(
        self,
        examples: Sequence[GenCacheExample],
        *,
        reflection: str | None = None,
    ) -> GeneratedSource:
        """Generate the restrictive regex/program guard stored with a cache."""
        reflection_block = ""
        if reflection:
            reflection_block = (
                "\nThe previous guard failed. Produce a corrected replacement after "
                f"addressing this feedback:\n{reflection}\n"
            )
        prompt = f"""Infer the common prompt structure in the examples below.

Write a complete Python program that:
1. receives the entire candidate prompt in ``sys.argv[1]``;
2. uses a detailed, restrictive regular expression to decide whether it has
   the same structure and response intent as the examples;
3. prints exactly ``True`` on a match and exactly ``False`` otherwise;
4. catches errors and prints ``False``;
5. works for unseen variable values and does not enumerate or hard-code only
   the exemplar prompts;
6. imports only from this allow-list: sys, re, json, ast, math, datetime,
   decimal, fractions, statistics, and string. Do not access files, the
   network, subprocesses, environment variables, or interpreter internals.
7. remains compact (prefer fewer than 80 lines) and accepts every supplied
   exemplar while still rejecting unrelated prompt families.
8. uses Python ``re`` syntax only: use ``[\\s\\S]`` to match any character and
   never use the JavaScript-only ``[^]`` pattern; compile only the final regex.
{reflection_block}

EXEMPLARS
{_format_prompt_examples(examples)}
"""
        return self._generate(prompt)

    def generate_program(
        self,
        examples: Sequence[GenCacheExample],
        *,
        reflection: str | None = None,
    ) -> GeneratedSource:
        """Generate or reflectively repair a reusable response program."""
        reflection_block = ""
        if reflection:
            reflection_block = (
                "\nThe previous program failed validation. Regenerate it after fixing "
                f"this ValidLLM feedback:\n{reflection}\n"
            )
        prompt = f"""Infer the common mapping from prompts to responses below.

Write a complete Python program that:
1. receives the entire candidate prompt in ``sys.argv[1]``;
2. extracts variable values with regular expressions and constructs the
   response in exactly the exemplars' format;
3. generalizes to unseen values instead of selecting or printing a stored
   exemplar response;
4. catches all errors and prints ``None`` when the prompt cannot be handled;
5. prints only the generated response on success;
6. imports only from this allow-list: sys, re, json, ast, math, datetime,
   decimal, fractions, statistics, and string. Do not access files, the
   network, subprocesses, environment variables, or interpreter internals.
7. never calls eval, exec, compile, __import__, open, input, globals, locals,
   vars, getattr, setattr, or delattr; parse and compute values explicitly.
8. remains compact (prefer fewer than 100 lines), avoids triple-quoted string
   literals, and uses joined ordinary strings when constructing long output.
{reflection_block}
EXEMPLARS
{_format_examples(examples)}
"""
        return self._generate(prompt)


class ValidLLM:
    """Provider-independent implementation of GenCache's ValidLLM role."""

    def __init__(self, llm: Any) -> None:
        self.llm = llm
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def validate(
        self,
        examples: Sequence[GenCacheExample],
        generated_outputs: Sequence[str],
    ) -> ValidationResult:
        if len(examples) != len(generated_outputs):
            raise ValueError("ValidLLM requires one generated output per exemplar")
        comparisons = []
        for index, (example, output) in enumerate(zip(examples, generated_outputs), start=1):
            comparisons.append(
                f"Comparison {index}\n"
                f"PROGRAM OUTPUT:\n{output}\n"
                f"GROUND TRUTH:\n{example.response}"
            )
        prompt = """Validate every comparison below.

For JSON objects, require the same keys and semantically equivalent values;
extra keys are invalid. For short phrases, code, identifiers, and structured
actions, require exact values. For ordinary text, allow paraphrases only when
all key facts and the required format are preserved. Treat null and None as
equivalent and ignore inconsequential punctuation or numeric formatting.

Return exactly:
{"valid": [0, 1, ...], "reason": "one concise combined explanation"}

The valid list must contain exactly one 0-or-1 judgment per comparison.

""" + "\n\n++++++++++++++++++++\n\n".join(comparisons)
        response = self.llm.generate(prompt, system=_VALID_SYSTEM, json_mode=True, temperature=0.0)
        text, usage = _response_text_and_usage(response)
        self.calls += 1
        self.prompt_tokens += usage.prompt_tokens
        self.completion_tokens += usage.completion_tokens
        payload = _extract_json_object(text)
        raw_valid = payload.get("valid")
        if not isinstance(raw_valid, list) or len(raw_valid) != len(examples):
            raise ValueError("ValidLLM returned a valid list with the wrong length")
        if any(type(value) is not int or value not in (0, 1) for value in raw_valid):
            raise ValueError("ValidLLM judgments must be integer 0 or 1 values")
        reason = payload.get("reason", "")
        if not isinstance(reason, str):
            raise ValueError("ValidLLM reason must be a string")
        return ValidationResult(valid=tuple(raw_valid), reason=reason, usage=usage)


class UnsafeProgramError(ValueError):
    """Raised when generated source requests capabilities GenCache does not need."""


class ProgramExecutor:
    """Execute a generated GenCache program with a narrow local capability set.

    This is not an operating-system security boundary, but it blocks dangerous
    imports/calls, runs Python in isolated mode in a fresh temporary directory,
    supplies a minimal environment, and enforces time/output limits.  It is a
    materially safer reproduction of upstream's direct ``subprocess.run``.
    """

    _ALLOWED_IMPORTS = {
        "ast",
        "datetime",
        "decimal",
        "fractions",
        "json",
        "math",
        "re",
        "statistics",
        "string",
        "sys",
    }
    _BANNED_CALLS = {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "open",
        "setattr",
        "vars",
    }
    _BANNED_ATTRIBUTES = {
        "chmod",
        "connect",
        "fork",
        "kill",
        "modules",
        "popen",
        "remove",
        "rename",
        "replace",
        "rmdir",
        "spawn",
        "system",
        "unlink",
        "write_bytes",
        "write_text",
    }

    def __init__(self, *, timeout_s: float = 2.0, max_output_chars: int = 100_000) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if max_output_chars < 1:
            raise ValueError("max_output_chars must be positive")
        self.timeout_s = timeout_s
        self.max_output_chars = max_output_chars

    def validate_source(self, source: str) -> None:
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            raise UnsafeProgramError(f"invalid Python: {exc.msg}") from exc
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if root not in self._ALLOWED_IMPORTS:
                        raise UnsafeProgramError(f"import of {alias.name!r} is not allowed")
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".", 1)[0]
                if node.level or root not in self._ALLOWED_IMPORTS:
                    raise UnsafeProgramError(f"import from {node.module!r} is not allowed")
            elif isinstance(node, ast.Name):
                if (
                    (node.id.startswith("__") and node.id != "__name__")
                    or node.id in self._BANNED_CALLS
                ):
                    raise UnsafeProgramError(f"name {node.id!r} is not allowed")
            elif isinstance(node, ast.Attribute):
                if node.attr.startswith("__") or node.attr in self._BANNED_ATTRIBUTES:
                    raise UnsafeProgramError(f"attribute {node.attr!r} is not allowed")
                if isinstance(node.value, ast.Name) and node.value.id == "sys" and node.attr != "argv":
                    raise UnsafeProgramError(f"sys.{node.attr} is not allowed")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in self._BANNED_CALLS:
                    raise UnsafeProgramError(f"call to {node.func.id!r} is not allowed")

    def execute(self, source: str, prompt: str) -> ProgramExecutionResult:
        try:
            self.validate_source(source)
        except UnsafeProgramError as exc:
            return ProgramExecutionResult(ok=False, error=str(exc))

        try:
            with tempfile.TemporaryDirectory(prefix="attrsc-gencache-") as tmp_dir:
                program_path = os.path.join(tmp_dir, "runnable_code.py")
                with open(program_path, "w", encoding="utf-8") as handle:
                    handle.write(source)
                completed = subprocess.run(
                    [sys.executable, "-I", "-S", program_path, prompt],
                    cwd=tmp_dir,
                    env={"PYTHONIOENCODING": "utf-8"},
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                    check=False,
                )
        except subprocess.TimeoutExpired:
            return ProgramExecutionResult(ok=False, error="program execution timed out")
        except OSError as exc:
            return ProgramExecutionResult(ok=False, error=f"program execution failed: {exc}")

        stdout = completed.stdout.strip()
        stderr = completed.stderr.strip()
        if completed.returncode != 0:
            return ProgramExecutionResult(
                ok=False,
                output=stdout[: self.max_output_chars],
                error=(stderr or f"program exited with status {completed.returncode}")[: self.max_output_chars],
            )
        if len(stdout) > self.max_output_chars:
            return ProgramExecutionResult(ok=False, error="program output exceeded the configured limit")
        return ProgramExecutionResult(ok=True, output=stdout, error=stderr[: self.max_output_chars])


def guard_matches(output: str, *, upstream_stdout_semantics: bool = False) -> bool:
    """Interpret a generated prompt guard's stdout.

    Upstream GenCache calls ``bool(answer)`` on subprocess stdout, so even the
    string ``"False"`` is accepted. The strict default retains the corrected
    interpretation, while experiments can explicitly reproduce upstream.
    """
    normalized = output.strip().lower()
    if upstream_stdout_semantics:
        return bool(normalized)
    return normalized in {"1", "true"}


def usable_program_output(output: str) -> bool:
    """Reject GenCache's specified failure sentinels and empty output."""
    normalized = output.strip()
    lowered = normalized.lower()
    return bool(normalized) and lowered not in {"none", "null"} and not lowered.startswith("none:")
