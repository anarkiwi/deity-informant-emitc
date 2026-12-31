"""Recover counted loops from unsigned induction variables in the scheduled CFG."""

from collections import Counter

from .arithmetic import ctype


def _trip(start, change, test, typ):
    """A descending sequence exits when its next subtraction wraps above the start."""
    if typ not in ("i8", "i16", "i32", "i64"):
        return None
    modulus = 1 << int(typ[1:])
    first, delta, limit = (n % modulus for n in (start, change, test))
    step = modulus - delta
    if first >= delta or limit != step - 1:
        return None
    return first, step


def _match(actions, bounds, defs, incoming, fn):
    begin, end = bounds
    if not begin or end - begin < 6:
        return None
    depth, _, _, _ = actions[begin]
    _, kind, entry, initial = actions[begin - 1]
    if kind != "copy":
        return None
    name, indices = entry
    if incoming[name] != 2 or len(indices) != 1:
        return None
    header = fn.by_name[name]
    if len(header.args) != 1 or actions[begin + 1][2] is not header:
        return None
    ((counter, typ),) = header.args
    _, kind, back, latch = actions[end - 1]
    if kind != "copy" or back[0] != name or latch.name != "cf.cond_br":
        return None
    body = actions[begin + 1 : end - 1]
    tail = len(body) - 3
    if body[tail][1] == "block":
        if len(body[tail][2].ops) != 1:
            return None
        tail -= 1
    if body[tail][1] != "if" or body[tail][2] or body[tail][3] is not latch or body[-1][2] != "}":
        return None
    exit_action = body[-2]
    if exit_action[1] == "return":
        if (
            exit_action[3].args
            or depth != 1
            or any(
                kind != "block" or len(node.ops) != 1 or node.ops[0] is not exit_action[3]
                for _, kind, node, _ in actions[end + 1 :]
            )
        ):
            return None
    elif exit_action[2] != "break;":
        return None
    step_var = latch.args[back[1][0]]
    condition = latch.args[0]
    if step_var not in fn.inline or condition not in fn.inline:
        return None
    step, cmp = defs[step_var], defs[condition]
    if (
        step.name != "arith.addi"
        or cmp.name != "arith.cmpi"
        or cmp.int_prop("predicate") not in (0, 2, 3, 6, 7)
    ):
        return None
    if step.args[0] != counter or cmp.args[0] != counter:
        return None
    constants = [defs.get(v) for v in (initial.args[indices[0]], step.args[1], cmp.args[1])]
    if any(op is None or op.name != "arith.constant" for op in constants):
        return None
    start, change, limit = (op.int_prop("value") for op in constants)
    predicate = cmp.int_prop("predicate")
    if predicate in (2, 3) and (start < 0 or limit < 0):
        return None
    trip = _trip(start, change, limit - (predicate in (2, 6)), typ)
    if not trip or (cmp.int_prop("predicate") == 0 and trip[1] != 1):
        return None
    blocks = {block for _, kind, block, _ in body[:tail] if kind == "block"}
    if any(
        counter in fn.operands.get(latch.args[i], (latch.args[i],))
        for _, kind, edge, op in actions[end + 1 :]
        if kind == "copy" and op is latch
        for i in edge[1]
    ):
        return None
    if any(
        counter in fn.operands.get(a, (a,))
        for block in fn.blocks
        if block not in blocks
        for op in block.ops
        for a in op.args
    ):
        return None
    if any(kind == "goto" or text == "continue;" for _, kind, text, _ in body[:tail]):
        return None
    var = fn.values[counter]
    if any(
        v != counter and value == var and v not in fn.forwarded for v, value in fn.values.items()
    ):
        return None
    if any(kind == "goto" and fn.by_name[target] in blocks for _, kind, target, _ in actions):
        return None
    first, stride = trip
    if stride == 1:
        line = f"for ({ctype(typ)} {var} = {first + 1}u; {var}-- > 0u;) {{"
    else:
        line = f"for ({ctype(typ)} {var} = {first}u; {var} <= {first}u; {var} -= {stride}u) {{"
    locations = tuple(
        op.where for op in (initial, *constants, step, cmp, latch, exit_action[3]) if op
    )
    return var, line, locations, len(body) - tail


def _local(fn, value):
    """An expression can refer to a field of a block-local multiple result."""
    return any(
        fn.values.get(v, "").partition(".")[0] in fn.local_defs
        for v in fn.operands.get(value, (value,))
    )


def _single_exit(actions, fn):
    """Move work on a loop's sole break edge after the loop."""
    opened = {}
    for i, (depth, kind, text, _) in enumerate(actions):
        if kind == "line" and text == "for (;;) {":
            opened[depth] = i
        elif kind == "line" and text == "}" and depth in opened:
            begin = opened.pop(depth)
            body = actions[begin + 1 : i]
            breaks = [j for j, (_, _, x, _) in enumerate(body) if x == "break;"]
            if len(breaks) != 1 or any(k == "goto" for _, k, _, _ in body):
                continue
            at = breaks[0]
            if body[at][0] != depth + 2 or at + 1 >= len(body) or body[at + 1][2] != "}":
                continue
            start = next((j for j in range(at - 1, -1, -1) if body[j][0] == depth + 1), None)
            if start is None or body[start][1] not in ("if", "unless") or start + 1 == at:
                continue
            move = body[start + 1 : at]
            if any(
                k == "block" and any(not op.res or op.res[0] not in fn.inline for op in b.ops[:-1])
                for _, k, b, _ in move
            ):
                continue
            if any(
                k == "select" or (op and any(_local(fn, arg) for arg in op.args))
                for _, k, _, op in move
            ):
                continue
            moved = {b.name for _, k, b, _ in move if k == "block"}
            if any(k == "goto" and target in moved for _, k, target, _ in actions):
                continue
            if any(x == "continue;" or k == "goto" for _, k, x, _ in move):
                continue
            actions[begin + 2 + start : i + 1] = [
                *body[at:],
                actions[i],
                *((d - 2, k, x, o) for d, k, x, o in move),
            ]


def counted(actions, fn):
    """Fold single-entry loops with an unobserved final counter and no bypass of the latch."""
    actions = list(actions)
    if not any(text == "for (;;) {" for _, _, text, _ in actions):
        return actions
    _single_exit(actions, fn)
    defs = {v: op for b in fn.blocks for op in b.ops for v in op.res}
    incoming = Counter(edge[0] for _, kind, edge, _ in actions if kind == "copy")
    opened = {}
    for i, (depth, kind, text, _) in enumerate(actions):
        if kind == "line" and text == "for (;;) {":
            opened[depth] = i
        elif kind == "line" and text == "}" and depth in opened:
            begin = opened.pop(depth)
            result = _match(actions, (begin, i), defs, incoming, fn)
            if result:
                var, line, locs, n = result
                fn.local_defs.add(var)
                actions[begin - 1] = (depth, "induction", (line, locs), None)
                actions[begin] = (depth, "skip", None, None)
                actions[i - 1 - n : i] = [(depth, "skip", None, None)] * (n + 1)
    return _post_test([a for a in actions if a[1] != "skip"], fn)


def _post_test(actions, fn):
    """A loop whose last statement only exits has a post-test."""
    opened = {}
    for i, (depth, kind, text, _) in enumerate(actions):
        if kind == "line" and text == "for (;;) {":
            opened[depth] = i
        elif kind == "line" and text == "}" and depth in opened:
            start = opened.pop(depth)
            if i - start < 4 or actions[i - 2][2] != "break;" or actions[i - 1][2] != "}":
                continue
            level, guard, terms, branch = actions[i - 3]
            if level != depth + 1 or guard not in ("if", "unless") or terms:
                continue
            if any(k == "goto" or x == "continue;" for _, k, x, _ in actions[start + 1 : i - 3]):
                continue
            if branch.args[0] not in fn.inline or _local(fn, branch.args[0]):
                continue
            actions[start] = (depth, "line", "do {", branch)
            actions[i - 3 : i] = [(depth, "skip", None, None)] * 3
            actions[i] = (depth, "post", guard == "if", branch)
    return (a for a in actions if a[1] != "skip")
