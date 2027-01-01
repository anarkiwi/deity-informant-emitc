"""Names for proven address constants and physical storage views."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .expressions import Expr, constant


@dataclass(slots=True)
class Flow:
    """Proven sources and destinations for interprocedural value naming."""

    views: set[str] = field(default_factory=set)
    storage: set[str] = field(default_factory=set)
    outputs: dict[tuple[str, int, int], dict[int, str]] = field(default_factory=dict)
    origins: set[str] = field(default_factory=set)
    weak: set[tuple[str, int]] = field(default_factory=set)
    joins: set[str] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class Semantics:
    """Optional storage, indexed constructor and call operand semantics."""

    addresses: dict[tuple[str, int], dict[int, str]] = field(default_factory=dict)
    views: dict[tuple[str, int], str] = field(default_factory=dict)
    records: dict[str, tuple[str, tuple[str, ...]]] = field(default_factory=dict)
    indexed: dict[str, tuple[str, int, int, str]] = field(default_factory=dict)
    parameters: dict[str, tuple[str, ...]] = field(default_factory=dict)
    sinks: dict[tuple[str, int] | tuple[str, int, str], str] = field(default_factory=dict)
    values: dict[str, str] = field(default_factory=dict)
    flow: Flow | None = None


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
            yield op.args[0], module.indexed[name][3], True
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
                yield v, hint or params[i], bool(hint)


def _merge(hints, key, label):
    """Each role can change from unknown to unique to ambiguous."""
    if key not in hints:
        hints[key] = label
        return True
    if hints[key] is not None and hints[key] != label:
        hints[key] = None
        return True
    return False


def _call_roles(fn):
    """Collect direct operand roles before propagating them across branches."""
    layout = fn.module.semantics
    hints, explicit = {}, set()
    if layout.parameters or fn.module.indexed or layout.sinks:
        calls = [
            (op, op.prop("callee")[1:])
            for block in fn.blocks
            for op in block.ops
            if op.name == "func.call"
        ]
        for v, label, direct in _call_hints(fn, calls):
            _merge(hints, v, label)
            if direct:
                explicit.add(v)
    return hints, explicit


def _spread(edges, labels):
    """Each vertex changes at most twice, from absent to named to conflicting."""
    pending = list(labels)
    while pending:
        key = pending.pop()
        for target in edges.get(key, ()):
            if _merge(labels, target, labels[key]):
                pending.append(target)


def _copies(fn):
    for block in fn.blocks:
        op = block.ops[-1]
        for target, indices, _ in op.edges():
            for (arg, _), i in zip(fn.by_name[target].args, indices, strict=True):
                yield op.args[i], arg


def _propagate(fn, hints):
    """Only an edge copy transfers a role to an incoming alternative."""
    incoming = defaultdict(list)
    for source, target in _copies(fn):
        incoming[target].append(source)
    _spread(incoming, hints)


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


def _tag(where):
    """The printed name of a name location, None for any other location."""
    if not where.startswith('"'):
        return None
    end = 1
    while where[end] != '"':
        end += 2 if where[end] == "\\" else 1
    return where[1:end] if end > 1 and where[end + 1 : end + 2] in ("", "(") else None


def origin(fn, op, allowed=None):
    """Return the common semantic role of a result shared by one or more sites."""

    def role(where):
        if (tag := _tag(where)) and (allowed is None or tag in allowed):
            return fn.module.semantics.values.get(tag)
        return None

    name = role(op.where)
    if name and all(role(where) == name for where in fn.shared.get(op, ())):
        return name
    return None


def _value_names(fn):
    """Only materialized single results with matching origins have fallback roles."""
    fallback = {}
    if fn.module.semantics.values:
        for block in fn.blocks:
            for op in block.ops:
                if len(op.res) == 1 and fn.values.get(op.res[0]) in fn.locals:
                    if name := origin(fn, op):
                        fallback[op.res[0]] = name
    return fallback


def _storage_names(fn, hints, explicit, fallback):
    """Prefer the target of a proven read or update to a callee's parameter name."""
    layout = fn.module.semantics
    if not (layout.views or layout.records):
        return
    for block in fn.blocks:
        for op in block.ops:
            update = op.name == "memref.store" and op in fn.updates
            if op.name != "memref.load" and not update:
                continue
            key = op.args[0] if update else op.res[0]
            if len(op.args) != 2 + update or key in explicit or fn.values.get(key) not in fn.locals:
                continue
            if key in hints and hints[key] is None:
                continue
            if (
                fn.module.options.reuse_temporaries
                and key not in hints
                and not (update or fallback.get(key))
            ):
                continue
            array = fn.values.get(op.args[-2])
            index = fn.forwarded.get(op.args[-1], op.args[-1])
            base = fn.offsets.get(index, (0,))[0]
            label = op.record_field or layout.views.get((array, base))
            if not label or array in layout.records and not op.record_field:
                continue
            compact = (
                layout.parameters
                or layout.indexed
                or layout.sinks
                or op.record_field
                or fallback.get(key)
            )
            if update:
                label = f"next_{label}"
            elif not compact or label.startswith(fn.module.prefix):
                label = f"{fn.module.prefix}load_{label}"
            hints[key] = label


def name_locals(fn, record_indices, roles=None):
    """Rename existing storage only when all its SSA occupants agree."""
    params = fn.module.semantics.parameters.get(fn.name)
    hints, explicit = _call_roles(fn)
    if hints:
        _propagate(fn, hints)
    if record_indices:
        for v, name in fn.values.items():
            if v in record_indices and name in fn.locals:
                hints.setdefault(v, "record_index")
    fallback = _value_names(fn)
    _storage_names(fn, hints, explicit, fallback)
    if roles:
        hints.update(roles)
        if params:
            weak = fn.module.semantics.flow.weak
            params = tuple(
                (roles.get(v) or hint) if (fn.name, i) in weak else hint
                for i, ((v, _), hint) in enumerate(zip(fn.blocks[0].args, params, strict=True))
            )
    if not (hints or params or fallback):
        return
    args = [fn.values[v] for v, _ in fn.blocks[0].args]
    slots = fn.locals.keys() | set(args)
    labels, primary = {}, {}
    for v, name in fn.values.items():
        if name in slots:
            if fallback and v in hints:
                primary[name] = None
            _merge(labels, name, hints.get(v, fallback.get(v)))
    taken, suffixes = fn.module.unavailable.copy(), Counter()
    renames = {}
    if params:
        for name, hint in zip(args, params, strict=True):
            renames[name] = _unique(hint, taken, suffixes)
    for name, hint in (primary | labels).items():
        if hint and name not in renames:
            renames[name] = _unique(hint, taken, suffixes)
    fn.values = {v: renames.get(name, name) for v, name in fn.values.items()}
    fn.locals = {renames.get(name, name): typ for name, typ in fn.locals.items()}
    fn.local_defs = {renames.get(name, name) for name in fn.local_defs}
