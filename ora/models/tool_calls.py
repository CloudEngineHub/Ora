"""Parse serialized tool calls into the structured chat-template format."""

from __future__ import annotations

import ast
import json
import math
import operator
from typing import Any

_MAX_LITERAL_UNITS = 100_000
_MAX_INTEGER_BITS = 4096


class ToolCallParseError(ValueError):
    """A serialized tool-call payload cannot be converted safely."""


def _normalize_call(call: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(call, dict):
        raise ValueError(f"tool call must be an object, got {type(call).__name__}")
    function = call.get("function", call)
    if not isinstance(function, dict):
        raise ValueError(f"tool call function must be an object, got {type(function).__name__}")
    name = function.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"tool call function name must be a non-empty string, got {name!r}")
    arguments = function.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise ValueError(f"tool call arguments string is not valid JSON for function {name!r}: {exc}") from exc
    if not isinstance(arguments, dict):
        raise ValueError(
            f"tool call arguments for function {name!r} must decode to an object, got {type(arguments).__name__}"
        )
    normalized = {
        **{key: value for key, value in call.items() if key not in ("name", "arguments", "function", "type")},
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }
    return normalized


def _split_top_level(text: str, separators: str) -> list[str]:
    parts: list[str] = []
    start = 0
    depth = 0
    quote: str | None = None
    triple = False
    escaped = False
    i = 0
    while i < len(text):
        char = text[i]
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif triple and text.startswith(quote * 3, i):
                quote = None
                triple = False
                i += 2
            elif not triple and char == quote:
                quote = None
        elif char in ("'", '"'):
            quote = char
            triple = text.startswith(char * 3, i)
            if triple:
                i += 2
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
            if depth < 0:
                raise ValueError("tool call payload has an unmatched closing bracket")
        elif char in separators and depth == 0:
            part = text[start:i].strip()
            if part:
                parts.append(part)
            start = i + 1
        i += 1
    if quote is not None:
        raise ValueError("tool call payload has an unterminated string literal")
    if depth != 0:
        raise ValueError("tool call payload has unbalanced brackets")
    part = text[start:].strip()
    if part:
        parts.append(part)
    if not parts:
        raise ValueError("tool call payload is empty")
    return parts


def _split_python_calls(text: str) -> list[str]:
    return _split_top_level(text, "\n\r;")


def _literal_units(value: Any) -> int:
    if isinstance(value, (str, bytes)):
        return len(value)
    if isinstance(value, (list, tuple)):
        return 1 + sum(_literal_units(item) for item in value)
    if isinstance(value, dict):
        return 1 + sum(_literal_units(key) + _literal_units(item) for key, item in value.items())
    return 1


def _validate_literal_budget(value: Any) -> Any:
    if isinstance(value, int) and not isinstance(value, bool) and value.bit_length() > _MAX_INTEGER_BITS:
        raise ValueError(f"tool call integer exceeds {_MAX_INTEGER_BITS} bits")
    units = _literal_units(value)
    if units > _MAX_LITERAL_UNITS:
        raise ValueError(f"tool call expanded literal exceeds {_MAX_LITERAL_UNITS} units")
    return value


def _literal_value(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return _validate_literal_budget(node.value)
    if isinstance(node, ast.Name):
        constants = {"true": True, "false": False, "null": None}
        if node.id in constants:
            return constants[node.id]
        return _validate_literal_budget(node.id)
    if isinstance(node, ast.List):
        return _validate_literal_budget([_literal_value(item) for item in node.elts])
    if isinstance(node, ast.Tuple):
        return _validate_literal_budget(tuple(_literal_value(item) for item in node.elts))
    if isinstance(node, ast.Dict):
        return _validate_literal_budget(
            {_literal_value(key): _literal_value(value) for key, value in zip(node.keys, node.values, strict=True)}
        )
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _literal_value(node.operand)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError("tool call unary operators require a numeric literal")
        return _validate_literal_budget(value if isinstance(node.op, ast.UAdd) else -value)
    if isinstance(node, ast.BinOp):
        left = _literal_value(node.left)
        right = _literal_value(node.right)
        if isinstance(node.op, ast.Mult):
            if isinstance(left, int) and isinstance(right, (str, bytes, list, tuple)):
                repeat, value = left, right
            elif isinstance(right, int) and isinstance(left, (str, bytes, list, tuple)):
                repeat, value = right, left
            else:
                repeat = None
            if repeat is not None:
                if repeat < 0 or repeat > 10_000:
                    raise ValueError(f"tool call argument repetition must be between 0 and 10000, got {repeat}")
                if _literal_units(value) * repeat > _MAX_LITERAL_UNITS:
                    raise ValueError(f"tool call expanded literal exceeds {_MAX_LITERAL_UNITS} units")
                return _validate_literal_budget(value * repeat)
        if (
            isinstance(left, (int, float))
            and not isinstance(left, bool)
            and isinstance(right, (int, float))
            and not isinstance(right, bool)
        ):
            operations = {
                ast.Add: operator.add,
                ast.Sub: operator.sub,
                ast.Mult: operator.mul,
                ast.Div: operator.truediv,
                ast.FloorDiv: operator.floordiv,
                ast.Mod: operator.mod,
                ast.Pow: operator.pow,
            }
            operation = operations.get(type(node.op))
            if operation is None:
                raise ValueError(f"unsupported tool call arithmetic operator: {type(node.op).__name__}")
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError(f"tool call exponent magnitude must be at most 100, got {right}")
            result = operation(left, right)
            if isinstance(result, float) and not math.isfinite(result):
                raise ValueError("tool call arithmetic produced a non-finite value")
            return _validate_literal_budget(result)
    raise ValueError(f"tool call argument is not a supported literal: {ast.unparse(node)!r}")


def _parse_python_call(call_text: str) -> dict[str, Any]:
    open_paren = call_text.find("(")
    if open_paren <= 0:
        raise ValueError(f"tool call must have function_name(keyword=value) form: {call_text!r}")
    name = call_text[:open_paren].strip()
    if not name:
        raise ValueError(f"tool call function name is empty: {call_text!r}")
    if not call_text.endswith(")"):
        raise ValueError(f"tool call must end with ')': {call_text!r}")
    arguments_text = call_text[open_paren + 1 : -1].strip()
    arguments: dict[str, Any] = {}
    if arguments_text:
        for argument in _split_top_level(arguments_text, ","):
            if argument.lstrip().startswith("**"):
                raise ValueError(f"tool call {name!r} uses **kwargs expansion, which is not supported")
            key, separator, value_text = argument.partition("=")
            key = key.strip()
            if not separator or not key:
                raise ValueError(
                    f"tool call {name!r} uses a positional or malformed argument {argument!r}; "
                    "only keyword arguments are supported"
                )
            if key in arguments:
                raise ValueError(f"tool call {name!r} repeats argument {key!r}")
            try:
                value_node = ast.parse(value_text.strip(), mode="eval").body
            except SyntaxError as exc:
                raise ValueError(f"tool call {name!r} argument {key!r} has invalid literal syntax: {exc.msg}") from exc
            arguments[key] = _literal_value(value_node)
            _validate_literal_budget(arguments)
    try:
        arguments = json.loads(json.dumps(arguments, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"tool call {name!r} arguments are not JSON-serializable") from exc
    return {"type": "function", "function": {"name": name, "arguments": arguments}}


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse OpenAI JSON arrays or newline-separated Python-style calls.

    The Python-style form is ``function_name(keyword=value)``. Function names
    may contain spaces or dots, matching published MMIL datasets. Argument
    values are parsed without executing code.
    """
    try:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return [_parse_python_call(call) for call in _split_python_calls(text)]
        if not isinstance(payload, list):
            raise ValueError(f"tool_call payload must be a JSON array, got {type(payload).__name__}")
        return [_normalize_call(call) for call in payload]
    except (ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
        raise ToolCallParseError(str(exc)) from exc
