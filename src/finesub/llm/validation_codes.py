"""Machine codes for the LLM layer's validation errors.

A validation error is a message for the model and for a human reading the run: it names rows, source ids and
the text the model wrote. Telemetry may count *kinds* of errors but never ship their text, so every validator
emits a `CodedError` -- the same message, a `str` like before, carrying a short snake_case ``code`` that says
which check failed (``repeat_id``, ``empty_text``, ...). Every consumer that treats the errors as strings
(repair prompts, exchange logs, reports, the agent runtime) keeps working unchanged.

There is no registry: a code is a free snake_case word chosen at the check, reused for the same kind of check
elsewhere. A message that lost its code (``str(error)``, a JSON round trip, an exception's ``str``) counts as
``uncoded``; `test/test_llm_validation_codes.py` keeps the validators from appending a bare string.

Wherever a record carries ``validation_errors``, it also carries ``validation_error_codes``: the codes in the
same order (`error_codes`). `knowledge.base.append_task_artifact` adds them to every mapping in a task artifact
payload that has the one and not the other.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

#: The code of an error that carries none: produced outside the covered validators, or lost on the way.
UNCODED = "uncoded"


class CodedError(str):
    """A validation message (the ``str`` itself) with the machine ``code`` of the check that produced it.

    String operations (``strip``, ``+``, formatting) return plain ``str``: the code rides the object, so pass
    the error itself along, not a string made from it."""

    code: str

    def __new__(cls, code: str, message: str) -> "CodedError":
        obj = super().__new__(cls, message)
        obj.code = code
        return obj

    def __getnewargs__(self) -> tuple[str, str]:  # pickling and copy keep the code
        return self.code, str.__str__(self)

    def __repr__(self) -> str:
        return f"coded({self.code!r}, {str.__repr__(self)})"


def coded(code: str, message: Any) -> CodedError:
    """``message`` as a `CodedError` of ``code``."""

    return CodedError(code, str(message) if not isinstance(message, str) else str.__str__(message))


def error_code(error: Any) -> str:
    """The code ``error`` carries, ``uncoded`` when it has none."""

    code = getattr(error, "code", None)
    return code if isinstance(code, str) and code else UNCODED


def error_codes(errors: Iterable[Any] | None) -> list[str]:
    """The codes of ``errors``, in their order."""

    return [error_code(error) for error in errors or ()]


def keep_text(error: Any) -> str:
    """``error`` as a string that keeps its code: a `CodedError` passes through, anything else is ``str()``-ed.

    Use it where a value is normalised with ``str(item)``, which would drop the code."""

    return error if isinstance(error, str) else str(error)


def from_exception(code: str, exc: BaseException) -> CodedError:
    """A validation error raised as an exception: its message (``str(exc)``), with the code it was raised with
    when its one argument is a `CodedError`, else ``code``."""

    args = getattr(exc, "args", ())
    if len(args) == 1 and isinstance(args[0], CodedError):
        return args[0]
    return coded(code, str(exc))


def restore(messages: Sequence[Any] | None, codes: Sequence[Any] | None) -> list[Any]:
    """Messages read back from JSON with their parallel ``codes`` list, as `CodedError` again (a message with no
    code beside it stays as it is)."""

    codes = list(codes or ())
    out: list[Any] = []
    for index, message in enumerate(messages or ()):
        code = codes[index] if index < len(codes) else None
        out.append(coded(code, message) if isinstance(code, str) and code and code != UNCODED else message)
    return out


def with_codes(payload: Any) -> Any:
    """``payload`` with ``validation_error_codes`` beside every ``validation_errors`` list it holds, at any depth;
    a mapping that already has codes keeps them. Returns a new structure; leaves the input untouched."""

    if isinstance(payload, Mapping):
        out = {key: with_codes(value) for key, value in payload.items()}
        errors = payload.get("validation_errors")
        if isinstance(errors, (list, tuple)) and "validation_error_codes" not in payload:
            out["validation_error_codes"] = error_codes(errors)
        return out
    if isinstance(payload, list):
        return [with_codes(item) for item in payload]
    if isinstance(payload, tuple):
        return tuple(with_codes(item) for item in payload)
    return payload


def record_refusal(artifact_dir: Any, stage: str, task_id: str, call: str, errors: Iterable[Any]) -> None:
    """A reply the stage refused, as a ``<stage>_validation`` task artifact: the call and its errors, which the
    writer gives their codes. For the stages whose response record is written before the reply is checked
    (pass 3, the speaker judge); the correction window keeps its verdict in its own response record."""

    if artifact_dir is None:
        return
    from .knowledge.base import append_task_artifact

    append_task_artifact(artifact_dir, kind=f"{stage}_validation", task_id=task_id,
                         payload={"call": call, "validation_ok": False, "validation_errors": list(errors)})
