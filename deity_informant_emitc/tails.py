"""Share matching instruction prefixes and suffixes of disjoint arms in SSA form."""

from collections import Counter
from dataclasses import replace

from .ir import Block, Op


def _key(op, aliases):
    return (
        op.name,
        op.props,
        op.record_field,
        tuple(map(tuple, op.types)),
        tuple(aliases.get(v, v) for v in op.args),
    )


def _prefix(block):
    for op in block.ops[:-1]:
        yield op
        if op.name in ("memref.store", "func.call"):
            break


def _hoist(block, left, right, origins):
    """Match read-only dependencies independent of order up to the first effect."""
    prefix = list(_prefix(left))
    available = {_key(op, {}): op for op in prefix}
    reads = {op for op in prefix if op.name == "memref.load"}
    matches = {}
    aliases = {}
    for other in _prefix(right):
        op = available.pop(_key(other, aliases), None)
        if op is None:
            if other.name == "memref.load":
                reads.add(other)
            continue
        if op.name in ("memref.store", "func.call") and reads:
            break
        reads.discard(op)
        matches[op] = other
        aliases.update(zip(other.res, op.res))
    if not any(op.name in ("func.call", "memref.store", "memref.load") for op in matches):
        return {}
    left.ops = [op for op in left.ops if op not in matches]
    removed = set(matches.values())
    right.ops = [op for op in right.ops if op not in removed]
    for op in right.ops:
        op.args = [aliases.get(v, v) for v in op.args]
    for op, other in matches.items():
        op.parent = block
        origins[op] = (
            *origins.get(op, ()),
            other.where,
            *other.record_origins,
            *origins.get(other, ()),
        )
    block.ops[-1:-1] = [op for op in prefix if op in matches]
    return aliases


def _defaults(blocks, incoming, constants):
    """Initialize a repeated literal once before entering a switch.

    A block argument keeps the default live to the cases which use it. Normal
    edge allocation decides whether the result can occupy the same storage.
    """
    materialized = set()
    entry = next(iter(blocks.values()))
    for block in list(blocks.values()):
        term = block.ops[-1]
        if term.name != "cf.switch" or term.types[0][0] == "i1":
            continue
        groups = {}
        for name in term.succs:
            edge = blocks[name].ops[-1]
            if incoming[name] != 1 or edge.name != "cf.br":
                continue
            for i, var in enumerate(edge.args):
                if var in constants and constants[var].parent in (block, entry):
                    counts = groups.setdefault((edge.succs[0], i), {})
                    counts.setdefault(var, []).append(edge)
        dispatch = Block(f"{block.name}.dispatch")
        initial = []
        for (_, i), choices in groups.items():
            val, edges = max(choices.items(), key=lambda pair: len(pair[1]))
            if len(edges) < 2:
                continue
            tmp = f"{dispatch.name}.{len(initial)}"
            dispatch.args.append((tmp, constants[val].types[1][0]))
            materialized.add(tmp)
            initial.append(val)
            for edge in edges:
                edge.args[i] = tmp
        if initial:
            term.parent = dispatch
            dispatch.ops.append(term)
            blocks[dispatch.name] = dispatch
            types = [t for _, t in dispatch.args]
            block.ops[-1] = Op(
                "cf.br", [], initial, "", [], (types, []), block, [dispatch.name], term.where
            )
    return materialized


def _predicate_values(blocks, incoming, constants):
    """The phi of one and zero on a conditional diamond is the predicate."""
    aliases = {}
    for b in blocks.values():
        term = b.ops[-1]
        if term.name != "cf.cond_br":
            continue
        edges = []
        for target, indices, _ in term.edges():
            other = blocks[target].ops[-1]
            if incoming[target] == 1 and other.name == "cf.br":
                edges.append((other.succs[0], other.args))
            else:
                edges.append((target, [term.args[i] for i in indices]))
        dest, left = edges[0]
        other, right = edges[1]
        if dest != other or incoming[dest] != 2 or dest == b.name:
            continue
        for (var, typ), yes, no in zip(blocks[dest].args, left, right, strict=True):
            if yes not in constants or no not in constants:
                continue
            if constants[yes].int_prop("value") != 1 or constants[no].int_prop("value") != 0:
                continue
            value = term.args[0]
            if typ != "i1":
                out = f"pred.{var}"
                cast = "arith.index_castui" if typ == "index" else "arith.extui"
                b.ops.insert(
                    -1, Op(cast, [out], [value], "", [], (["i1"], [typ]), b, where=term.where)
                )
                value = out
            aliases[var] = value
    return aliases


def _chains(blocks, incoming):
    """Join linear chains before determining expression lifetimes."""
    children = {
        edge.succs[0]
        for block in blocks.values()
        if (edge := block.ops[-1]).name == "cf.br"
        and not edge.args
        and incoming[edge.succs[0]] == 1
    }
    children.discard(next(iter(blocks)))
    for block in list(blocks.values()):
        if block.name in children:
            continue
        while (edge := block.ops[-1]).name == "cf.br" and edge.succs[0] in children:
            child = blocks.pop(edge.succs[0])
            for op in child.ops:
                op.parent = block
            block.ops[-1:] = child.ops


def _switch_arguments(term, constants, origins):
    """Share edges that pass the selector as a case-specific literal."""
    selector = term.args[0]
    types = term.types[0]
    modulus = 1 << int(types[0][1:])
    edges = term.edges()
    # Preserve literals common to several labels in the same argument position.
    uses = Counter(
        (dest, slot, term.args[i]) for dest, indices, _ in edges for slot, i in enumerate(indices)
    )
    groups = {}
    for dest, indices, case in edges:
        values = []
        for slot, i in enumerate(indices):
            arg = term.args[i]
            if (
                case is not None
                and types[i] == types[0]
                and arg in constants
                and uses[dest, slot, arg] == 1
                and constants[arg].int_prop("value") % modulus == case % modulus
            ):
                arg = selector
            values.append(arg)
        groups.setdefault((dest, tuple(values)), []).append(indices)
    locations = []
    for (_, values), arms in groups.items():
        if len(arms) < 2:
            continue
        for arm in arms:
            for i, value in zip(arm, values, strict=True):
                if value != term.args[i]:
                    locations.append(constants[term.args[i]].where)
                    term.args[i] = value
    if locations:
        origins[term] = tuple(locations)


def common_arms(blocks):
    """Factor before expression sinking so moved effects retain load dependencies."""
    incoming = Counter(t for block in blocks.values() for t in block.ops[-1].succs)
    _chains(blocks, incoming)
    origins = {}
    constants = {
        op.res[0]: op for b in blocks.values() for op in b.ops if op.name == "arith.constant"
    }
    aliases = _predicate_values(blocks, incoming, constants)
    for block in list(blocks.values()):
        term = block.ops[-1]
        if term.name == "cf.switch":
            _switch_arguments(term, constants, origins)
        if term.name != "cf.cond_br" or any(incoming[t] != 1 for t in term.succs):
            continue
        left, right = (blocks[t] for t in term.succs)
        if left.args or right.args or block in (left, right):
            continue
        aliases.update(_hoist(block, left, right, origins))
        if tail := _factor(left, right, origins):
            blocks[tail.name] = tail
    if aliases:
        for var, source in aliases.items():
            while source in aliases:
                source = aliases[source]
            aliases[var] = source
        for block in blocks.values():
            for op in block.ops:
                op.args = [aliases.get(v, v) for v in op.args]
    return origins, _defaults(blocks, incoming, constants)


def _suffix(left, right):
    pairs = []
    for a, b in zip(reversed(left.ops), reversed(right.ops)):
        if (
            a.name != b.name
            or a.types != b.types
            or a.props != b.props
            or a.succs != b.succs
            or a.record_field != b.record_field
        ):
            break
        pairs.append((a, b))
    if not any(a.name in ("memref.store", "func.call") for a, _ in pairs):
        return []
    return pairs[::-1]


def _factor(left, right, origins):
    """Build a shared tail. Differing values enter as block arguments."""
    if left.ops[-1].name not in ("cf.br", "func.return"):
        return None
    pairs = _suffix(left, right)
    if not pairs:
        return None
    local = {v: w for a, b in pairs for v, w in zip(a.res, b.res)}
    right_local = set(local.values())
    refs = {
        op.res[0]: op
        for block in (left, right)
        for op in block.ops
        if op.name == "memref.get_global"
    }
    tail = Block(f"{left.name}.join")
    inputs = {}
    mapped = {}
    for a, b in pairs:
        for x, y, typ in zip(a.args, b.args, a.types[0]):
            if (x, y) in mapped:
                continue
            if x in local or y in right_local:
                if local.get(x) != y:
                    return None
                v = x
            elif x == y:
                v = x
            elif typ.startswith("memref"):
                if x not in refs or y not in refs or refs[x].props != refs[y].props:
                    return None
                v = f"{tail.name}.ref{len(tail.ops)}"
                tail.ops.append(replace(refs[x], res=[v], parent=tail))
            else:
                v = f"{tail.name}.arg{len(inputs)}"
                inputs[x, y] = typ
                tail.args.append((v, typ))
            mapped[x, y] = v
    for a, b in pairs:
        a.args = [mapped[x, y] for x, y in zip(a.args, b.args)]
        a.parent = tail
        tail.ops.append(a)
        origins[a] = (*origins.get(a, ()), b.where, *b.record_origins, *origins.get(b, ()))
    for i, block in enumerate((left, right)):
        edge = Op(
            "cf.br",
            [],
            [key[i] for key in inputs],
            "",
            [],
            (list(inputs.values()), []),
            block,
            [tail.name],
            block.ops[-1].where,
        )
        block.ops[-len(pairs) :] = [edge]
    return tail
