"""Every validation error the LLM layer produces carries a machine code (`finesub.llm.validation_codes`).

Telemetry counts the codes, never the messages (they hold subtitle text, ids and the model's output), so an
error appended as a bare string would count as ``uncoded`` and say nothing. Two halves:

* `test_validators_append_no_bare_strings`: an AST scan. **Its scan surface is `SCANNED` below and nothing
  else** -- the validator modules whose messages reach ``validation_errors`` (correction CSV, patches, the
  inline proofread turn, pass 3's and the speaker judge's answers, the agent runtime and its validators, the
  request turn's shape check, session contracts). In those files it flags a string built in place (a literal,
  an f-string, a ``+`` or ``.join``/``.format`` of one, either branch of a conditional) that is not wrapped in
  ``coded(...)`` and is

  - appended or inserted into a name ending in ``errors`` (``errors.append(f"...")``), or extended into one
    from a list or tuple literal;
  - an element of a list or tuple literal passed as ``errors=`` / ``patch_errors=`` (a bare string there is a
    prompt template's text and passes);
  - an argument of ``AnswerError(...)``, ``ValidationResult.repairable(...)`` / ``.blocked(...)``;
  - returned (alone, or in a list or tuple literal) from a function whose name ends in ``_error`` or ``_errors``.

  It cannot see a message built in a variable first and appended later, a module constant, or a list returned
  from a function with another name; the behavioural tests below cover the main validators end to end.
* behavioural tests: real validators on malformed input, every error coded, and the task-artifact writer
  putting ``validation_error_codes`` beside ``validation_errors``.
"""

from __future__ import annotations

import ast
import json
import pickle
from pathlib import Path

import pytest

from finesub.llm import validation_codes
from finesub.llm.validation_codes import UNCODED, CodedError, coded, error_codes, restore, with_codes

LLM = Path(__file__).resolve().parents[1] / "src" / "finesub" / "llm"

#: The validator modules the AST guard reads (relative to `src/finesub/llm`).
SCANNED = (
    "output_protocol.py",
    "correction_patch.py",
    "inline_proofread.py",
    "session_contract.py",
    "output_tags.py",
    "agent/agent_validators.py",
    "agent/agent_task_runtime.py",
    "stages/correction/attempts.py",
    "stages/correction/request_turn.py",
    "stages/proofread/answers.py",
    "stages/speaker_judge/answers.py",
    "stages/speaker_judge/patch.py",
)

_STR_METHODS = {"join", "format", "strip", "rstrip", "lstrip"}
_ERROR_CALLS = {"AnswerError", "repairable", "blocked"}
_ERROR_KEYWORDS = {"errors", "patch_errors"}


def _bare_string(node: ast.AST | None) -> bool:
    """Whether ``node`` builds a message in place without `coded`."""

    if node is None:
        return False
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str) and bool(node.value)
    if isinstance(node, ast.JoinedStr):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _bare_string(node.left) or _bare_string(node.right)
    if isinstance(node, ast.IfExp):
        return _bare_string(node.body) or _bare_string(node.orelse)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _STR_METHODS:
        return _bare_string(node.func.value) or any(_bare_string(arg) for arg in node.args)
    return False


def _bare_items(node: ast.AST | None) -> bool:
    """A bare string, or a list or tuple literal holding one (one level of nesting for returned tuples)."""

    if _bare_string(node):
        return True
    if isinstance(node, (ast.List, ast.Tuple)):
        return any(_bare_string(item) or (isinstance(item, (ast.List, ast.Tuple)) and _bare_items(item))
                   for item in node.elts)
    return False


def _terminal_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):
        return _terminal_name(node.value)
    return ""


def _call_name(node: ast.Call) -> str:
    return _terminal_name(node.func)


class _Scan(ast.NodeVisitor):
    def __init__(self, path: str) -> None:
        self.path = path
        self.functions: list[str] = []
        self.hits: list[str] = []

    def _hit(self, node: ast.AST, what: str) -> None:
        self.hits.append(f"{self.path}:{node.lineno}: {what}")

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.functions.append(node.name)
        self.generic_visit(node)
        self.functions.pop()

    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

    def visit_Return(self, node: ast.Return) -> None:
        name = self.functions[-1].lower() if self.functions else ""
        if name.endswith(("_error", "_errors")) and _bare_items(node.value):
            self._hit(node, f"{self.functions[-1]} returns an uncoded message")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Attribute) and _terminal_name(func.value).lower().endswith("errors"):
            if func.attr == "append" and node.args and _bare_string(node.args[0]):
                self._hit(node, "appends an uncoded message")
            elif func.attr == "insert" and len(node.args) > 1 and _bare_string(node.args[1]):
                self._hit(node, "inserts an uncoded message")
            elif func.attr == "extend" and node.args and isinstance(node.args[0], (ast.List, ast.Tuple)) \
                    and _bare_items(node.args[0]):
                self._hit(node, "extends with an uncoded message")
        if _call_name(node) in _ERROR_CALLS and any(_bare_string(arg) for arg in node.args):
            self._hit(node, f"{_call_name(node)}(...) gets an uncoded message")
        for keyword in node.keywords:
            # a list or tuple only: a bare `errors="..."` is a prompt template's text, not a list of errors
            if keyword.arg in _ERROR_KEYWORDS and isinstance(keyword.value, (ast.List, ast.Tuple)) \
                    and _bare_items(keyword.value):
                self._hit(node, f"{keyword.arg}= holds an uncoded message")
        self.generic_visit(node)


def _scan(relative: str, root: Path = LLM) -> list[str]:
    scan = _Scan(relative)
    scan.visit(ast.parse((root / relative).read_text(encoding="utf-8")))
    return scan.hits


def test_scanned_modules_exist() -> None:
    """A renamed module would drop out of the scan silently."""

    assert [path for path in SCANNED if not (LLM / path).is_file()] == []


def test_validators_append_no_bare_strings() -> None:
    hits = [hit for path in SCANNED for hit in _scan(path)]
    assert hits == [], "wrap each validation message in validation_codes.coded(code, ...):\n" + "\n".join(hits)


def test_guard_flags_the_shapes_it_claims(tmp_path: Path) -> None:
    """The scan itself: each shape in the module docstring is flagged, its coded form is not."""

    source = '''
def check(errors, row):
    errors.append(f"Row {row} repeats.")
    errors.append(coded("repeat_id", f"Row {row} repeats."))
    errors.extend(["a" + str(row)])
    errors.insert(0, "first")
    raise AnswerError("no block")

def build():
    return Outcome("x", errors=("plain",)), Outcome("x", errors=(coded("c", "fine"),)), load(errors="text")

def _row_error(row):
    return f"Row {row} bad"

def _row_errors(row):
    return [coded("c", f"Row {row} bad")]
'''
    (tmp_path / "probe.py").write_text(source, encoding="utf-8")
    hits = _scan("probe.py", tmp_path)
    assert [hit.split(":")[1] for hit in hits] == ["3", "5", "6", "7", "10", "13"]


# -- the module itself ----------------------------------------------------------------------------------------


def test_coded_error_is_the_message_with_a_code() -> None:
    error = coded("repeat_id", "Row 2 repeats source id 3.")
    assert error == "Row 2 repeats source id 3." and isinstance(error, str)
    assert error.code == "repeat_id"
    assert json.dumps([error]) == json.dumps(["Row 2 repeats source id 3."])
    copied = pickle.loads(pickle.dumps(error))
    assert copied == error and copied.code == "repeat_id"
    assert error_codes([error, "bare"]) == ["repeat_id", UNCODED]
    assert restore(["a", "b"], ["x", UNCODED])[0].code == "x"
    assert not isinstance(restore(["a", "b"], ["x", UNCODED])[1], CodedError)


def test_with_codes_puts_codes_beside_every_list() -> None:
    payload = {"validation_errors": [coded("a", "m")],
               "nested": [{"validation_errors": ["plain"]}],
               "kept": {"validation_errors": [], "validation_error_codes": ["already"]}}
    out = with_codes(payload)
    assert out["validation_error_codes"] == ["a"]
    assert out["nested"][0]["validation_error_codes"] == [UNCODED]
    assert out["kept"]["validation_error_codes"] == ["already"]
    assert "validation_error_codes" not in payload  # the input is left as it was


# -- real validators ------------------------------------------------------------------------------------------


def _all_coded(errors) -> None:  # noqa: ANN001
    assert errors, "the malformed input should fail"
    assert [error for error in errors if not isinstance(error, CodedError)] == []


def _segments():
    from finesub.llm.chunking import SubtitleSegment

    return [SubtitleSegment(id=str(index), start=float(index), end=float(index) + 0.9, text=f"line {index}")
            for index in range(1, 5)]


def test_correction_csv_errors_are_coded() -> None:
    from finesub.llm.output_protocol import output_csv_header, validate_translated_csv_text

    header = output_csv_header(start=False, polished=False, spk=False)
    rows = "\n".join([
        header,
        "sub|1,1|x|y|high|",        # repeats an id
        "sub|9|x|y|high|",          # unknown id
        "sub|2||y|high|",           # empty corrected text
        "sub|4,3|x|y|high|",        # out of source order
        "a|b",                      # cell count
    ])
    result = validate_translated_csv_text(f"<translated>\n{rows}\n</translated>", _segments())
    _all_coded(result.errors)
    codes = set(error_codes(result.errors))
    assert {"repeat_id", "unknown_id", "empty_text", "source_order", "cell_count"} <= codes
    _all_coded(validate_translated_csv_text("no block", _segments()).errors)


def test_patch_and_judge_errors_are_coded() -> None:
    from finesub.llm.stages.speaker_judge.answers import survey
    from finesub.llm.stages.speaker_judge.patch import RepairBase, apply_patch

    read = survey('<judge>\nnot json\n{"id": "x", "track": "s1"}\n{"id": "a", "track": "s9"}\n</judge>',
                  ["a", "b"], [1, 2])
    _all_coded(read.errors)
    assert set(error_codes(read.errors)) == {"json_parse", "unknown_id", "invalid_answer", "missing_rows"}
    _all_coded(survey("nothing", ["a"], [1]).errors)
    merge = apply_patch(RepairBase(text="", ids=("a",), rows=(), pending=("a",), faulty=()),
                        "<patch>\nnot a row\n</patch>")
    _all_coded(merge.errors)


def test_proofread_answer_errors_are_coded() -> None:
    from finesub.llm.stages.proofread.answers import AnswerError, parse_changes
    from finesub.llm.validation_codes import from_exception

    for text in ("nothing", "<proofread>\n9|1|a|b|why\n</proofread>", "<proofread>\n1|1|=|=|why\n</proofread>"):
        with pytest.raises(AnswerError) as raised:
            parse_changes(text, 2)
        assert from_exception("proofread_answer", raised.value).code != "proofread_answer"


def test_runtime_keeps_codes_through_its_json_state(tmp_path: Path) -> None:
    """A task row is JSON on disk: its codes ride beside the messages and come back on `task_record`."""

    from finesub.llm.agent.agent_task_runtime import ValidationResult, _set_validation_errors, _validation_errors

    result = ValidationResult.repairable(coded("repeat_id", "Row 1 repeats."), "bare").normalized()
    assert error_codes(result.errors) == ["repeat_id", UNCODED]
    task: dict = {}
    _set_validation_errors(task, result.errors)
    task = json.loads(json.dumps(task))
    assert task["validation_error_codes"] == ["repeat_id", UNCODED]
    assert error_codes(_validation_errors(task)) == ["repeat_id", UNCODED]


def test_task_artifact_record_carries_the_codes(tmp_path: Path) -> None:
    from finesub.llm.knowledge.base import TASK_ARTIFACT_FILENAME, append_task_artifact
    from finesub.llm.output_protocol import validate_translated_csv_text

    result = validate_translated_csv_text("no block", _segments())
    append_task_artifact(tmp_path, kind="correction_window_response", task_id="t",
                         payload={"validation_ok": result.ok, "validation_errors": result.errors})
    record = json.loads((tmp_path / TASK_ARTIFACT_FILENAME).read_text(encoding="utf-8").splitlines()[0])
    payload = record["payload"]
    assert payload["validation_errors"] == list(result.errors)
    assert payload["validation_error_codes"] == error_codes(result.errors)
    assert UNCODED not in payload["validation_error_codes"]


def test_module_has_no_registry() -> None:
    """Codes are free words chosen at the check (owner 2026-12-14): no central table to keep in step."""

    assert not [name for name, value in vars(validation_codes).items()
                if name.isupper() and isinstance(value, (set, frozenset, dict, list, tuple))]
