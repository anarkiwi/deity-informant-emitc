"""Track MLIR value origins forward and destination roles backward across copies."""

from collections import defaultdict

from .expressions import constant
from .semantics import _call_hints, _copies, _merge, _spread, origin


def _forward(outgoing, incoming, sources):
    """Every alternative must have a known and identical source, including loop entries."""
    labels = sources.copy()
    for node in outgoing:
        if node not in incoming:
            labels.setdefault(node, None)
    _spread(outgoing, labels)
    unresolved = outgoing.keys() - labels.keys()
    if unresolved:
        labels.update(dict.fromkeys(unresolved))
        _spread(outgoing, labels)
    return labels


def _storage(fn, op, flow):
    array = fn.values.get(op.args[-2])
    if op.record_field:
        return op.record_field
    if array in flow.storage:
        return array
    index = fn.forwarded.get(op.args[-1], op.args[-1])
    if index in fn.offsets:
        base = fn.offsets[index][0]
    elif index in fn.zeros:
        base = 0
    else:
        return None
    name = fn.module.semantics.views.get((array, base))
    return name if name in flow.views else None


def _destination(fn, call, roles):
    for (name, address, value), fields in fn.module.semantics.flow.outputs.items():
        if call.prop("callee") != "@" + name:
            continue
        if max(address, value) >= len(call.args):
            raise ValueError("output operand out of range")
        bits = constant(fn.values.get(call.args[address]))
        if bits is not None and (role := fields.get(bits)):
            _merge(roles, (fn, call.args[value]), role)


def _paired(lo, hi):
    if lo and lo.endswith("_lo") and hi == lo[:-3] + "_hi":
        return lo[:-3]
    return None


def _symmetric(ops, labels):
    """Alternatives x+y and x-y identify the base and adjustment of one result."""
    roles = {}
    for (fn, value), op in ops.items():
        if op.name != "arith.select" or not (name := labels.get((fn, value))):
            continue
        a, b = (ops.get((fn, v)) for v in op.args[1:])
        if not a or not b or {a.name, b.name} != {"arith.addi", "arith.subi"}:
            continue
        if a.name == "arith.addi":
            a, b = b, a
        if a.args in (b.args, b.args[::-1]):
            for v, suffix in zip(a.args, ("_base", "_delta"), strict=True):
                if (cast := ops.get((fn, v))) and cast.name == "arith.extui":
                    v = cast.args[0]
                _merge(roles, (fn, v), name + suffix)
    return roles


def _adjustments(ops, labels):
    """Name the other operand of an update with a common input and output role."""
    deltas = _symmetric(ops, labels)
    for (fn, value), name in labels.items():
        if not name or not (op := ops.get((fn, value))):
            continue
        if op.name == "arith.andi":
            a, b = op.args
            if constant(fn.values.get(b)) is None or not (op := ops.get((fn, a))):
                continue
        if op.name not in ("arith.addi", "arith.subi"):
            continue
        a, b = op.args
        if op.name == "arith.addi" and labels.get((fn, b)) == name:
            a, b = b, a
        if labels.get((fn, a)) != name:
            continue
        if (ext := ops.get((fn, b))) and ext.name == "arith.extui":
            b = ext.args[0]
        if (fn, b) not in labels:
            _merge(deltas, (fn, b), name + "_delta")
    return deltas


def resolve(functions, layout):
    """Resolve a role only along explicit value transfers within this module."""
    flow = layout.flow
    private = {fn.name: fn for fn in functions if fn.op.prop("sym_visibility") == "private"}
    incoming, outgoing = defaultdict(set), defaultdict(set)
    sources, sinks, writes, joins, defs = {}, {}, {}, {}, {}

    def copy(a, b):
        outgoing[a].add(b)
        incoming[b].add(a)

    def call(fn, op):
        name = op.prop("callee")[1:]
        _destination(fn, op, sinks)
        if name in flow.joins:
            if tuple(map(tuple, op.types)) != (("i8", "i8"), ("i16",)):
                raise ValueError("expected a byte pair join")
            joins[fn, op.res[0]] = tuple((fn, v) for v in op.args)
        elif callee := private.get(name):
            for actual, (formal, _) in zip(op.args, callee.blocks[0].args, strict=True):
                copy((fn, actual), (callee, formal))
            for i, v in enumerate(op.res):
                copy((callee, i), (fn, v))
        return op, name

    def collect(fn):
        calls = []
        for block in fn.blocks:
            for op in block.ops:
                if len(op.res) == 1:
                    defs[fn, op.res[0]] = op
                    if role := origin(fn, op, flow.origins):
                        sources[fn, op.res[0]] = role
                if op.name == "func.call":
                    calls.append(call(fn, op))
                elif op.name == "func.return":
                    for i, v in enumerate(op.args):
                        copy((fn, v), (fn, i))
                elif op.name == "arith.select":
                    for v in op.args[1:]:
                        copy((fn, v), (fn, op.res[0]))
                elif op.name in ("memref.load", "memref.store"):
                    if label := _storage(fn, op, flow):
                        if op.name == "memref.load":
                            sources[fn, op.res[0]] = label
                        else:
                            _merge(writes, (fn, op.args[0]), label)
        for source, target in _copies(fn):
            copy((fn, source), (fn, target))
        for v, label, direct in _call_hints(fn, calls):
            if direct:
                _merge(sinks, (fn, v), label)

    for fn in functions:
        collect(fn)

    labels = _forward(outgoing, incoming, sources)
    for key, (lo, hi) in joins.items():
        if stem := _paired(labels.get(lo), labels.get(hi)):
            sources[key] = stem
    if sources.keys() & joins.keys():
        labels = _forward(outgoing, incoming, sources)
    _spread(incoming, sinks)
    _spread(incoming, writes)
    known = writes | sinks | {k: r for k, r in labels.items() if r}
    result = defaultdict(dict)
    for (fn, v), role in (_adjustments(defs, known) | known).items():
        if isinstance(v, str) and (role is None or fn.module.local_role(role)):
            result[fn][v] = role
    return result
