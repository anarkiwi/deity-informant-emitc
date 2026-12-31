"""Read verified flat control-flow MLIR through the stock generic printer."""

from dataclasses import dataclass, field, replace
from functools import cached_property
from math import prod
import re
import subprocess

_PRINT = (
    "mlir-opt",
    "--mlir-print-op-generic",
    "--mlir-print-debuginfo",
    "--mlir-print-local-scope",
    "--mlir-print-elementsattrs-with-hex-if-larger=-1",
)
_HEAD = re.compile(r'(?:(%[\w$.-]+)(?::(\d+))? = )?"([\w.]+)"\(([^)]*)\)(?:\[([^\]]*)\])?\s*(.*)')
_BLOCK = re.compile(r"\^(\w+)(?:\((.*)\))?:(?:\s*//.*)?")
_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|->|[<({[\]})>,"]')
_PAIRS = {"(": ")", "[": "]", "<": ">", "{": "}"}


def _outer(text):
    """Positions of outer commas and ends of balanced groups in printer output."""
    ends = []
    for match in _TOKEN.finditer(text):
        token = match[0]
        if token in _PAIRS:
            ends.append(_PAIRS[token])
        elif token in _PAIRS.values():
            if not ends or token != ends.pop():
                raise ValueError(f"unmatched delimiter in {text}")
            if not ends:
                yield match.start()
        elif token == "," and not ends:
            yield match.start()
        elif token == '"':
            raise ValueError(f"unclosed string in {text}")
    if ends:
        raise ValueError(f"unclosed group in {text}")


def _group(text):
    """Contents and remainder of a leading delimited group."""
    end = next(_outer(text), None)
    if end is None:
        raise ValueError(f"expected delimited group in {text}")
    return text[1:end], text[end + 1 :].strip()


def type_list(text):
    """Split generic types or properties at outer commas."""
    text = text.strip()
    if text.startswith("("):
        inner, rest = _group(text)
        if not rest:
            text = inner
    result, start = [], 0
    for i in _outer(text):
        if text[i] == ",":
            result.append(text[start:i].strip())
            start = i + 1
    if text[start:]:
        result.append(text[start:].strip())
    return result


def _integer(text):
    return int({"true": "1", "false": "0"}.get(text, text))


@dataclass(eq=False)
class Block:
    name: str = ""
    args: list = field(default_factory=list)
    ops: list = field(default_factory=list)


@dataclass(eq=False)
class Op:
    name: str
    res: list
    args: list
    props: str
    regions: list
    types: tuple = ((), ())
    parent: Block | None = None
    succs: list = field(default_factory=list)
    where: str = ""
    attrs: str = ""
    record_field: str | None = field(default=None, kw_only=True)
    record_origins: tuple[str, ...] = field(default=(), kw_only=True)

    @cached_property
    def properties(self):
        items = (item.partition(" = ") for item in type_list(self.props))
        return {key: value.strip('"') for key, _, value in items}

    def prop(self, key):
        return self.properties.get(key)

    def int_prop(self, key):
        return _integer(self.prop(key).partition(" : ")[0])

    def ints(self, key):
        """Integer arrays and dense elements, expanding scalar splats."""
        value = self.prop(key)
        if value is None:
            return []
        if value.startswith("array<"):
            body = value[6:-1].partition(":")[2]
        elif value.startswith("dense<"):
            body, _, shape = value[6:].partition("> : ")
            if body and not body.startswith("["):
                dims = re.findall(r"([0-9]+)x", shape)
                return [_integer(body)] * prod(map(int, dims))
            body = body.replace("[", "").replace("]", "")
        else:
            raise ValueError(f"expected integer elements, got {value}")
        return [_integer(item.strip()) for item in body.split(",") if item.strip()]

    def edges(self):
        """Successor label, operand positions and branch case, None for default."""
        if self.name == "cf.br":
            return [(self.succs[0], list(range(len(self.args))), None)]
        if self.name == "cf.cond_br":
            _, n, _ = self.ints("operandSegmentSizes")
            return [
                (self.succs[0], list(range(1, n + 1)), True),
                (self.succs[1], list(range(n + 1, len(self.args))), False),
            ]
        if self.name == "cf.switch":
            _, n, _ = self.ints("operandSegmentSizes")
            out, at = [(self.succs[0], list(range(1, n + 1)), None)], n + 1
            for succ, k, case in zip(
                self.succs[1:],
                self.ints("case_operand_segments"),
                self.ints("case_values"),
                strict=True,
            ):
                out.append((succ, list(range(at, at + k)), case))
                at += k
            return out
        return []

    def redirect(self, target, make):
        """Return a branch with each edge to target replaced by make(branch, arguments)."""
        if target not in self.succs:
            return self
        sizes, successors = [], []
        keep = [] if self.name == "cf.br" else [0]
        for dst, indices, _ in self.edges():
            if dst == target:
                dst = make(self, tuple(self.args[i] for i in indices))
                indices = []
            successors.append(dst)
            keep.extend(indices)
            sizes.append(len(indices))
        props = self.props
        if len(keep) != len(self.args) and self.name != "cf.br":
            fields = self.properties.copy()
            fields["operandSegmentSizes"] = f"array<i32: 1, {sizes[0]}, {sum(sizes[1:])}>"
            if self.name == "cf.switch":
                segments = ", ".join(map(str, sizes[1:]))
                fields["case_operand_segments"] = (
                    f"array<i32: {segments}>" if segments else "array<i32>"
                )
            props = ", ".join(f"{key} = {value}" for key, value in fields.items())
        return replace(
            self,
            succs=successors,
            props=props,
            args=[self.args[i] for i in keep],
            types=([self.types[0][i] for i in keep], []),
        )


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
        if key in ("arg_attrs", "res_attrs") and not re.fullmatch(
            r"\[(?:\{(?:llvm\.zeroext)?\}(?:, )?)*\]", value
        ):
            raise ValueError(f"unsupported {key} on {op.name}")
        if key == "sym_visibility" and value not in ("private", "public"):
            raise ValueError(f"unsupported visibility {value}")


def _finish(op, tail):
    if tail.startswith("{"):
        raise ValueError(f"unsupported attributes on {op.name}")
    if op.props:
        _check(op)
    signature, _, location = tail.partition(" loc(")
    if not signature.startswith(": (") or not location.endswith(")"):
        raise ValueError(f"unsupported operation suffix {tail}")
    op.where, extra = _group("(" + location)
    if extra:
        raise ValueError(f"trailing operation syntax {extra}")
    inputs, outputs = _group(signature[2:])
    if not outputs.startswith("-> "):
        raise ValueError(f"missing result types in {tail}")
    op.types = type_list(inputs), type_list(outputs[3:])
    if len(op.args) != len(op.types[0]) or len(op.res) != len(op.types[1]):
        raise ValueError(f"unsupported signature {signature}")


def _read(lines, line, owner=None):
    head = _HEAD.fullmatch(line)
    if not head:
        raise ValueError(f"unsupported MLIR syntax {line}")
    result, count, name, args, succs, rest = head.groups()
    results = [result] if result else []
    if count:
        results = [f"{result}#{i}" for i in range(int(count))]
    props = ""
    if rest.startswith("<{"):
        group, rest = _group(rest)
        props = group[1:-1]
    op = Op(name, results, type_list(args), props, [])
    op.succs = [s[1:] for s in type_list(succs or "")]
    if rest == "({":
        if (owner, name) not in ((None, "builtin.module"), ("builtin.module", "func.func")):
            raise ValueError(f"unsupported region on {name}")
        blocks = []
        op.regions.append(blocks)
        for child in lines:
            if child.startswith("})"):
                rest = child[2:].strip()
                break
            if block := _BLOCK.fullmatch(child):
                args = []
                for arg in type_list(block[2] or ""):
                    var, typ = arg.split(": ", 1)
                    args.append((var, typ.partition(" loc(")[0]))
                blocks.append(Block(block[1], args))
            else:
                if not blocks:
                    blocks.append(Block())
                nested = _read(lines, child, name)
                nested.parent = blocks[-1]
                blocks[-1].ops.append(nested)
    _finish(op, rest)
    return op


def parse(text: str) -> Op:
    """Verify assembly, then import one module containing flat function bodies."""
    if not text.strip():
        raise ValueError("empty MLIR input")
    proc = subprocess.run(_PRINT, input=text, text=True, capture_output=True, check=False)
    if proc.returncode:
        raise ValueError(proc.stderr.strip())
    lines = (line.strip() for line in proc.stdout.splitlines() if line.strip())
    top = _read(lines, next(lines, ""))
    if (
        top.name != "builtin.module"
        or not top.regions
        or len(top.regions[0]) != 1
        or next(lines, None)
    ):
        raise ValueError("expected a single MLIR module")
    return top
