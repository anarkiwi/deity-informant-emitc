"""SSA lifetimes for expression placement and parallel edge assignments."""

from collections import defaultdict, deque

_REPEATED = {"arith.minui", "arith.maxui", "arith.minsi", "arith.maxsi", "arith.shrsi"}


def _targets(op, users, inline, aliases):
    """Find operations where an inlined value will be evaluated."""
    targets = set()
    pending = [op.res[0]]
    seen = set()
    while pending:
        value = pending.pop()
        if value in seen:
            continue
        seen.add(value)
        for user in users[value]:
            if user.res and (user.res[0] in inline or user.res[0] in aliases):
                pending.append(user.res[0])
            else:
                targets.add(user)
    return targets


def _scalar_reads(blocks, uses, inline, aliases, scalars):
    names, module = scalars
    preds = defaultdict(list)
    positions = {}
    for block in blocks:
        for target in block.ops[-1].succs:
            preds[target].append(block)
        for i, op in enumerate(block.ops):
            positions[op] = i

    def stable(start, name, targets):
        todo = [(t.parent, positions[t]) for t in targets]
        reached = set()
        while todo:
            block, stop = todo.pop()
            if (block, stop) in reached:
                continue
            reached.add((block, stop))
            for i in range(stop - 1, -1, -1):
                op = block.ops[i]
                if op is start:
                    break
                if (op.name == "func.call" and op.prop("callee")[1:] not in module.pure) or (
                    op.name == "memref.store" and names.get(op.args[1]) == name
                ):
                    return False
            else:
                todo.extend((p, len(p.ops)) for p in preds[block.name])
        return True

    for op in positions:
        if op.name != "memref.load" or op.res[0] in inline:
            continue
        name = names.get(op.args[0])
        if name not in module.scalars:
            continue
        targets = _targets(op, uses, inline, aliases)
        if any(u.succs and any(len(idx) > 1 for _, idx, _ in u.edges()) for u in targets):
            continue
        if targets and stable(op, name, targets):
            inline.add(op.res[0])


def expressions(blocks, uses, aliases, module):
    """Sink pure expressions and reads until a potentially aliasing write."""
    inline = set()
    names = {
        op.res[0]: op.prop("name")[1:]
        for b in blocks
        for op in b.ops
        if op.name == "memref.get_global"
    }
    constants = {op.res[0] for b in blocks for op in b.ops if op.name == "arith.constant"}
    retained = set(aliases.values())
    for block in blocks:
        at = {}
        writes = {}
        call = len(block.ops)
        for i in reversed(range(len(block.ops))):
            op = block.ops[i]
            at[op] = i
            if op.name == "func.call" and op.prop("callee")[1:] not in module.pure:
                call = i
            if op.name == "memref.store":
                writes[names.get(op.args[1])] = i
            if not op.res or op.name == "arith.constant":
                continue
            load = op.name == "memref.load"
            if load and module.options.preserve_loads:
                continue
            if op.name == "func.call" and len(op.res) == 1:
                value = op.res[0]
                users = uses[value]
                if (
                    op.prop("callee")[1:] in module.indexed
                    and users
                    and all(u.name == "func.call" and u.parent is block for u in users)
                ):
                    inline.add(value)
                    at[op] = max(at[u] for u in users)
                elif len(users) == 1 and value not in retained:
                    user = users[0]
                    direct = (
                        user.name == "func.return"
                        and user.args == [value]
                        and block.ops[i + 1] is user
                    )
                    if direct or (
                        op.prop("callee")[1:] in module.pure
                        and user.parent is block
                        and not user.succs
                        and user.name not in _REPEATED
                    ):
                        inline.add(value)
                        at[op] = i if direct else at[user]
                continue
            if not (op.name.startswith("arith.") or load):
                continue
            value = op.res[0]
            users = uses[value]
            if not users or value in aliases:
                continue
            name = names.get(op.args[0]) if load else None
            address = (
                op.name in ("arith.addi", "arith.subi")
                and op.args[1] in constants
                and all(
                    user.name == "arith.index_castui" and user.res[0] in aliases for user in users
                )
            )
            cheap = name in module.constants and all(
                arg in aliases or arg in constants for arg in op.args[1:]
            )
            cheap |= (
                op.name in ("arith.addi", "arith.subi")
                and op.args[1] in constants
                and all(user.name in ("func.call", "arith.andi") for user in users)
                and any(user.name == "func.call" for user in users)
            )
            if value in retained and not (address or cheap):
                continue
            if len(users) != 1 and name not in module.scalars and not cheap:
                continue
            if any(
                user.name in _REPEATED
                or (
                    user.succs
                    and (user.name == "cf.br" or user.args[0] != value)
                    and any(len(indices) > 1 for _, indices, _ in user.edges())
                )
                for user in users
            ):
                continue
            last = (
                len(block.ops) + 1
                if value in retained
                else max(at.get(user, len(block.ops) + 1) for user in users)
            )
            if load and name not in module.constants and last > min(call, writes.get(name, call)):
                continue
            inline.add(value)
            at[op] = last
    if module.scalars and not module.options.preserve_loads:
        _scalar_reads(blocks, uses, inline, aliases, (names, module))
    return inline


def expanded(blocks, inline, aliases):
    """Materialized operands consumed by each expression after inlining."""
    pending = {}
    defs = {
        op.res[0]: op
        for b in blocks
        for op in b.ops
        if op.res and (op.res[0] in inline or op.res[0] in aliases)
    }
    for value in defs:
        todo = [value]
        while todo:
            v = todo[-1]
            if v in pending:
                todo.pop()
                continue
            args = defs[v].args
            missing = [a for a in args if a in defs and a not in pending]
            if missing:
                todo.extend(missing)
            else:
                pending[v] = {a for arg in args for a in pending.get(arg, (arg,))}
    return pending


def _events(block, inline, pending):
    yield [v for v, _ in block.args], ()
    for op in block.ops:
        if not op.res or op.res[0] not in inline:
            yield op.res, {a for v in op.args for a in pending.get(v, (v,))}


def _conflicts(blocks, slots, inline, aliases):
    """Pairwise conflicts for edge candidates, using integer bit sets."""
    events, preds, live, needed, killed = {}, defaultdict(set), {}, {}, {}
    for b in blocks:
        for dst in b.ops[-1].succs:
            preds[dst].add(b.name)
        read = must = live[b.name] = 0
        rows = events[b.name] = []
        for defs, args in _events(b, inline, aliases):
            ids = [slots[v] for v in defs if v in slots]
            mask = sum(ids)
            used = sum(slots.get(v, 0) for v in args)
            rows.append((ids, mask, used))
            read |= used & ~must
            must |= mask
        needed[b.name], killed[b.name] = read, must
    queue = deque(reversed(live))
    pending = set(queue)
    while queue:
        dst = queue.popleft()
        pending.remove(dst)
        before = needed[dst] | (live[dst] & ~killed[dst])
        for src in preds[dst]:
            if before & ~live[src]:
                live[src] |= before
                if src not in pending:
                    pending.add(src)
                    queue.append(src)
    clash = defaultdict(int)
    for name, rows in events.items():
        current = live[name]
        for ids, mask, uses in reversed(rows):
            for bit in ids:
                clash[bit] |= current | mask
            current = uses | (current & ~mask)
    return clash


def coalesce(fn, reserved):
    """Share storage across edges unless the two sets of live ranges overlap."""
    blocks, values, locals_ = fn.blocks, fn.values, fn.locals
    params = {v for v, _ in blocks[0].args}
    by_name = fn.by_name
    edges = []
    slots = {}
    for b in blocks:
        op = b.ops[-1]
        for target, indices, _ in op.edges():
            for (dst, _), i in zip(by_name[target].args, indices, strict=True):
                src = op.args[i]
                if src in fn.names or dst in fn.names:
                    continue
                if src == dst or values.get(dst) not in locals_:
                    continue
                if src not in params and values.get(src) not in locals_:
                    continue
                edges.append((dst, src))
                for v in (dst, src):
                    if v not in slots:
                        slots[v] = 1 << len(slots)
    for v, name in values.items():
        if name in locals_ and v not in slots and v not in reserved and v not in fn.names:
            slots[v] = 1 << len(slots)
    clash = _conflicts(blocks, slots, fn.inline, fn.operands)
    leader = {v: v for v in slots}
    members = {v: [v] for v in slots}
    masks = slots.copy()
    for dst, src in edges:
        a, b = leader[dst], leader[src]
        if a == b or masks[a] & clash[slots[b]] or masks[b] & clash[slots[a]]:
            continue
        if a in params and b in params:
            continue
        if b in params or (a not in params and len(members[a]) < len(members[b])):
            a, b = b, a
        for v in members[b]:
            leader[v] = a
        members[a].extend(members.pop(b))
        masks[a] |= masks[b]
        clash[slots[a]] |= clash[slots[b]]
    if not fn.module.options.reuse_temporaries:
        return {values[v]: values[g] for v, g in leader.items() if v != g}
    colors = defaultdict(list)
    shared = {}
    for v in sorted(members, key=lambda k: -clash[slots[k]].bit_count()):
        if v in params or reserved.intersection(members[v]):
            continue
        pool = colors[locals_[values[v]]]
        for group in pool:
            if masks[v] & clash[slots[group]] or masks[group] & clash[slots[v]]:
                continue
            masks[group] |= masks[v]
            clash[slots[group]] |= clash[slots[v]]
            shared[v] = group
            break
        else:
            pool.append(v)
    return {values[v]: values[shared.get(g, g)] for v, g in leader.items() if v != shared.get(g, g)}


def forwarded(blocks, uses):
    """Replace value-preserving widenings by a read of their source storage.

    Promotion for an operation sensitive to width must be supplied by its own
    lowering. In particular the left operand of a right shift keeps its width.
    """
    aliases = {}
    for block in blocks:
        for op in block.ops:
            if op.name not in ("arith.extui", "arith.index_castui"):
                continue
            src, dst = op.types[0][0], op.types[1][0]
            if src not in ("i1", "i8", "i16") or dst not in ("i16", "index"):
                continue
            v = op.res[0]
            if all(_can_forward(user, dst) for user in uses[v]):
                aliases[v] = op.args[0]
    for v, src in aliases.items():
        while src in aliases:
            src = aliases[src]
        aliases[v] = src
    return aliases


def _can_forward(user, dst):
    if user.name in ("memref.store", "memref.load", "func.call", "func.return"):
        return True
    if dst == "index":
        return user.name in ("arith.addi", "arith.subi", "arith.muli")
    if user.name in (
        "arith.addi",
        "arith.subi",
        "arith.muli",
        "arith.shli",
        "arith.trunci",
        "arith.extui",
        "arith.index_castui",
        "arith.andi",
        "arith.ori",
        "arith.xori",
    ):
        return True
    if user.name == "arith.cmpi":
        return True
    return False


def guarded(blocks, inline, uses):
    """Find a scalar assigned and tested once on the next short-circuit arm."""
    found = {}
    for block in blocks:
        if len(block.ops) < 3 or block.ops[-1].name != "cf.cond_br":
            continue
        test = block.ops[-2]
        if (
            test.name != "arith.cmpi"
            or test.res[0] not in inline
            or block.ops[-1].args[0] != test.res[0]
        ):
            continue
        statements = [
            op
            for op in block.ops[:-2]
            if op.name not in ("arith.constant", "memref.get_global", "ub.poison")
            and (not op.res or op.res[0] not in inline)
        ]
        if not statements or len(statements) > 2:
            continue
        first = statements[0]
        if not first.res or first.name not in ("memref.load", "arith.addi", "arith.subi"):
            continue
        value = first.res[0]
        if test.args.count(value) != 1:
            continue
        other = test.args[1 - test.args.index(value)]
        if other in inline:
            continue
        if len(statements) == 2:
            store = statements[1]
            if store.name != "memref.store" or store.args[0] != value or len(uses[value]) != 2:
                continue
        elif first.name != "memref.load":
            continue
        found[block] = (first, statements[-1], test)
    return found


def constant_arguments(blocks, by_name):
    """Block arguments with a single literal value on every incoming edge."""
    literals = {op.res[0]: op for b in blocks for op in b.ops if op.name == "arith.constant"}
    incoming = defaultdict(set)
    for b in blocks:
        term = b.ops[-1]
        for dst, positions, _ in term.edges():
            for (v, _), i in zip(by_name[dst].args, positions, strict=True):
                if term.args[i] != v:
                    incoming[v].add(term.args[i])
    return {
        v: literals[src]
        for v, sources in incoming.items()
        if len(sources) == 1 and (src := next(iter(sources))) in literals
    }
