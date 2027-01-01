"""Validate the integer and control-flow subset supported by the C backend."""

from dataclasses import dataclass, field

from llvm_irbridge import ir
from llvm_irbridge.ir import Block, type_list

__all__ = ["Block", "Op", "parse", "type_list"]


@dataclass(eq=False)
class Op(ir.Op):
    """A verified operation with optional C record field provenance."""

    record_field: str | None = field(default=None, kw_only=True)
    record_origins: tuple[str, ...] = field(default=(), kw_only=True)


_FUNCTION = {"arg_attrs", "res_attrs", "no_inline"}
_SYMBOL = {"sym_name", "sym_visibility"}
_ALLOWED = {
    "builtin.module": _SYMBOL,
    "func.func": _SYMBOL | _FUNCTION | {"function_type"},
    "func.call": _FUNCTION | {"callee"},
    "memref.global": _SYMBOL | {"type", "initial_value", "constant"},
    "memref.get_global": {"name"},
    "arith.constant": {"value"},
    "arith.cmpi": {"predicate"},
    "cf.cond_br": {"operandSegmentSizes"},
    "cf.switch": {"operandSegmentSizes", "case_operand_segments", "case_values"},
    "ub.poison": {"value"},
}


def _check(op):
    """Only unsigned argument/result extension agrees with the emitter's integer ABI."""
    allowed = _ALLOWED.get(op.name, ())
    for key, value in op.properties.items():
        if key == "overflowFlags" and value == "#arith.overflow<none>":
            continue
        if key not in allowed:
            raise ValueError(f"unsupported property {key} on {op.name}")
        if key in ("arg_attrs", "res_attrs") and not (
            value.startswith("[")
            and value.endswith("]")
            and {"{}", "{llvm.zeroext}"}.issuperset(type_list(value[1:-1]))
        ):
            raise ValueError(f"unsupported {key} on {op.name}")
        if key == "sym_visibility" and value not in ("private", "public"):
            raise ValueError(f"unsupported visibility {value}")


def _validate(op, owner=None):
    if op.attrs:
        raise ValueError(f"unsupported attributes on {op.name}")
    if op.props:
        _check(op)
    if op.regions:
        if len(op.regions) != 1 or (owner, op.name) not in (
            (None, "builtin.module"),
            ("builtin.module", "func.func"),
        ):
            raise ValueError(f"unsupported region on {op.name}")
        for block in op.regions[0]:
            for child in block.ops:
                _validate(child, op.name)


def parse(text: str) -> Op:
    """Verify assembly, then import one module containing flat function bodies."""
    if not text.strip():
        raise ValueError("empty MLIR input")
    top = ir.parse(text, op_type=Op, module=True, unregistered=False)
    if top.name != "builtin.module" or not top.regions or len(top.regions[0]) != 1:
        raise ValueError("expected a single MLIR module")
    _validate(top)
    return top
