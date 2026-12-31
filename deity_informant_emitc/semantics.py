"""Names for proven address constants and physical storage views."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .expressions import Expr, constant


@dataclass(frozen=True, slots=True)
class Semantics:
    """Optional storage, indexed constructor and call operand semantics."""

    addresses: dict[tuple[str, int], dict[int, str]] = field(default_factory=dict)
    views: dict[tuple[str, int], str] = field(default_factory=dict)
    records: dict[str, tuple[str, tuple[str, ...]]] = field(default_factory=dict)
    indexed: dict[str, tuple[str, int, int, str]] = field(default_factory=dict)
    parameters: dict[str, tuple[str, ...]] = field(default_factory=dict)
    sinks: dict[tuple[str, int] | tuple[str, int, str], str] = field(default_factory=dict)


def _unique(stem, taken, suffixes):
    name = stem
    while name in taken:
        suffixes[stem] += 1
        name = f"{stem}_{suffixes[stem]}"
    taken.add(name)
    return name


def _call_hints(fn, calls):
    """Use the indexed destination only when it identifies a single constructor."""
    module = fn.module
    layout = module.semantics
    constructors = {op.res[0]: name for op, name in calls if name in module.indexed}
    for op, name in calls:
        if name in module.indexed:
            selector = op.args[0]
            # A macro argument has no implicit conversion to the parameter's byte type.
            fn.inline.discard(selector)
            yield selector, module.indexed[name][3]
            continue
        params = layout.parameters.get(name)
        if not (params or layout.sinks):
            continue
        destinations = {constructors[v] for v in op.args if v in constructors}
        destination = destinations.pop() if len(destinations) == 1 else None
        for i, v in enumerate(op.args):
            if v in constructors:
                continue
            hint = layout.sinks.get((name, i, destination)) or layout.sinks.get((name, i))
            if hint or params:
                yield fn.forwarded.get(v, v), hint or params[i]


def local_names(fn):
    """Infer direct call operands, reserving explicit parameter names first."""
    module = fn.module
    layout = module.semantics
    if not (layout.parameters or module.indexed or layout.sinks):
        return {}
    taken = module.unavailable.copy()
    suffixes = Counter()
    names = {}
    if params := layout.parameters.get(fn.name):
        for (arg, _), hint in zip(fn.blocks[0].args, params, strict=True):
            names[arg] = _unique(hint, taken, suffixes)
    calls = []
    skip = set(fn.literals)
    for block in fn.blocks:
        for op in block.ops:
            if op.name == "func.call":
                calls.append((op, op.prop("callee")[1:]))
            if op.name in ("arith.constant", "ub.poison") or len(op.res) > 1:
                skip.update(op.res)
    hints = defaultdict(set)
    for v, label in _call_hints(fn, calls):
        if v not in skip and v not in names:
            hints[v].add(label)
    for v, labels in hints.items():
        if len(labels) == 1:
            names[v] = _unique(next(iter(labels)), taken, suffixes)
    return names


def address_uses(blocks, semantics):
    """Name the literal operand, even when a computed address has other consumers."""
    if not semantics.addresses:
        return {}
    ops = [op for block in blocks for op in block.ops]
    additions = {op.res[0]: op for op in ops if op.name == "arith.addi"}
    uses = {}
    for op in ops:
        if op.name != "func.call":
            continue
        callee = op.prop("callee")[1:]
        for i, arg in enumerate(op.args):
            if names := semantics.addresses.get((callee, i)):
                if arg in additions:
                    add = additions[arg]
                    for pos in range(2):
                        uses[add, pos] = names
                else:
                    uses[op, i] = names
    return uses


def named_operands(fn, op, args):
    for i, value in enumerate(args):
        if (names := fn.addresses.get((op, i))) and (n := constant(value)) is not None:
            if n >= 0 and (name := names.get(n)):
                fn.module.define(name, f"0x{n:04x}u")
                args[i] = Expr(name, unsigned=True)
                if op.name == "arith.addi" and i == 1:
                    args.reverse()


def offsets(fn):
    """Factor an inlined, non-wrapping base + unsigned byte index."""
    if not fn.module.semantics.views:
        return {}
    result = {}
    widened = set()
    for block in fn.blocks:
        for op in block.ops:
            if op.name == "arith.extui" and op.types[0][0] == "i8":
                widened.add(op.res[0])
            if op.name != "arith.addi" or op.res[0] not in fn.inline:
                continue
            for i, arg in enumerate(op.args):
                base = constant(fn.values.get(arg))
                index = op.args[1 - i]
                if (
                    base is not None
                    and index in widened
                    and base + 255 < 1 << int(op.types[1][0][1:])
                ):
                    result[op.res[0]] = base, index
    return result


def access(fn, op, array, indices):
    mod = fn.module
    if record := mod.semantics.records.get(array):
        target = f"mlir_state.{record[0]}"
        if op.record_field is not None:
            return f"{target}[{indices[0]}].{op.record_field}"
        return f"((unsigned char *)&{target})[{indices[0]}]"
    target = f"mlir_state.{array}" if array in mod.members else array
    scalar = array in mod.scalars
    key = op.args[-1]
    if len(indices) == 1:
        index = fn.forwarded.get(key, key)
        base, selector = fn.offsets.get(index, (0, key))
        if name := mod.semantics.views.get((array, base)):
            mod.define(name, f"({target} + {base})" if base else f"({target})")
            target = name
            indices = [fn.values[selector]]
    if scalar:
        return target if key in fn.zeros else f"(&{target})[{indices[0]}]"
    return target + "".join(f"[{idx}]" for idx in indices)


def updates(fn):
    """Fuse adjacent load, unit step and store with identical SSA subscripts."""
    result = {}
    for block in fn.blocks:
        ops = block.ops
        for load, step, store in zip(ops, ops[1:], ops[2:]):
            if (
                load.name != "memref.load"
                or step.name not in ("arith.addi", "arith.subi")
                or store.name != "memref.store"
                or load.args != store.args[1:]
                or load.record_field != store.record_field
            ):
                continue
            if (
                load.res[0] not in fn.inline
                or fn.uses[load.res[0]] != [step]
                or step.args[0] != load.res[0]
                or step.res[0] != store.args[0]
                or step.types[1][0] in ("index", "i1")
            ):
                continue
            delta = constant(fn.values.get(step.args[1]))
            if delta not in (1, (1 << int(step.types[1][0][1:])) - 1):
                continue
            inc = (step.name == "arith.addi") == (delta == 1)
            result[step] = ("++" if inc else "--", store)
            result[store] = None
    return result


def name_loads(fn):
    """Name independent load results after their source view or field."""
    layout = fn.module.semantics
    if not (layout.views or layout.records):
        return
    owners = Counter(fn.values.values())
    used = fn.module.unavailable.union(fn.names.values())
    suffixes = Counter()
    for block in fn.blocks:
        for op in block.ops:
            if op.name != "memref.load" or len(op.args) != 2:
                continue
            key = op.res[0]
            old = fn.values.get(key)
            if key in fn.names or old not in fn.locals or owners[old] != 1:
                continue
            array = fn.values.get(op.args[0])
            index = fn.forwarded.get(op.args[1], op.args[1])
            base = fn.offsets.get(index, (0,))[0]
            label = op.record_field or layout.views.get((array, base))
            if not label or array in layout.records and not op.record_field:
                continue
            compact = layout.parameters or layout.indexed or layout.sinks or op.record_field
            stem = label
            if not compact or label.startswith(fn.module.prefix):
                stem = f"{fn.module.prefix}load_{label}"
            name = _unique(stem, used, suffixes)
            fn.values[key] = name
            if old in fn.local_defs:
                fn.local_defs.remove(old)
                fn.local_defs.add(name)
            fn.locals[name] = fn.locals.pop(old)
