"""Dominator-tree layout, preserving explicit transfers for irreducible edges."""

from collections import Counter, defaultdict
from typing import NamedTuple

import networkx as nx


def _layout(blocks, branches):
    entry = blocks[0].name
    graph = nx.DiGraph()
    graph.add_nodes_from(branches)
    graph.add_edges_from((n, e.target) for n, edges in branches.items() for e in edges)
    dom = nx.immediate_dominators(graph, entry)
    dom[entry] = entry
    order = list(reversed(list(nx.dfs_postorder_nodes(graph, entry))))
    rank = {n: i for i, n in enumerate(order)}
    back = defaultdict(set)
    incoming = Counter()
    for block in blocks:
        src = block.name
        if src not in dom:
            continue
        for edge in branches[src]:
            dst = edge.target
            parent = src
            while rank[parent] > rank[dst]:
                parent = dom[parent]
            if parent == dst:
                back[dst].add(src)
            else:
                incoming[dst] += 1

    # Reverse reachability stops at the dominating header, including for self edges.
    loops = {}
    for head, latches in back.items():
        members = loops[head] = {head}
        pending = list(latches)
        while pending:
            current = pending.pop()
            if current not in members:
                members.add(current)
                pending.extend(graph.pred[current])

    follows = set()
    for head, members in loops.items():
        exits = {t for n in members for t in graph[n] if t not in members}
        if len(exits) == 1:
            (dst,) = exits
            if dom[dst] == head:
                follows.add(dst)
    after = defaultdict(list)
    for node in order[1:]:
        parent = dom[node]
        if incoming[node] > 1 or node in follows:
            after[parent].append(node)
    for parent, siblings in after.items():
        if len(siblings) > 1 and graph.out_degree(parent) > 2:
            target = max(siblings, key=incoming.get)
            if target != siblings[0] and _independent(graph, parent, target, siblings):
                siblings.remove(target)
                siblings.insert(0, target)
    return order, loops, after


def _independent(graph, parent, target, siblings):
    """Can this switch join precede the other joins without a backward edge?"""
    seen = {parent, target}
    others = set(siblings)
    pending = [target]
    while pending:
        for pred in graph.pred[pending.pop()]:
            if pred not in seen:
                if pred in others:
                    return False
                seen.add(pred)
                pending.append(pred)
    return True


class _Edge(NamedTuple):
    op: object
    target: str
    indices: list
    labels: list

    def key(self):
        return self.target, tuple(self.op.args[i] for i in self.indices)


def _edges(op):
    """Combine switch labels whose simultaneous edge assignments are identical."""
    edges = {}
    for target, indices, case in op.edges():
        edge = _Edge(op, target, indices, [])
        edges.setdefault(edge.key(), edge).labels.append(case)
    return list(edges.values())


class _Region:
    """Structured statements and their enclosing control frames."""

    def __init__(self, kind, op=None, *, value=None, children=()):
        self.kind = kind
        self.op = op
        self.value = value
        self.children = children


def _expression_block(block, inline):
    return all(
        inst.name in ("arith.constant", "memref.get_global", "ub.poison")
        or inst.res
        and inst.res[0] in inline
        for inst in block.ops[:-1]
    )


def _contract(blocks, branches, inline, guardable):
    """Fuse a chain of single-use tests sharing an edge, including its arguments."""
    incoming = Counter(e.target for edges in branches.values() for e in edges)
    tests = {}
    entry = next(iter(blocks))
    for name, block in blocks.items():
        op = block.ops[-1]
        if op.name != "cf.cond_br" or len(branches.get(name, ())) != 2:
            continue
        terms = []
        while True:
            for i, edge in enumerate(branches[name]):
                dst = edge.target
                if (
                    dst in (entry, name)
                    or dst in tests
                    or edge.indices
                    or incoming[dst] != 1
                    or len(branches.get(dst, ())) != 2
                ):
                    continue
                child = blocks[dst]
                if (
                    child.ops[-1].name != "cf.cond_br"
                    or child not in guardable
                    and not _expression_block(child, inline)
                ):
                    continue
                common = branches[name][1 - i]
                shared = next(
                    (j for j, e in enumerate(branches[dst]) if e.key() == common.key()), None
                )
                if shared is None:
                    continue
                if not terms:
                    terms.append((block, True, None))
                terms.append((child, shared != i, not i))
                branches[name][i] = branches.pop(dst)[1 - shared]
                tests[name] = terms
                incoming[common.target] -= 1
                break
            else:
                break
    return tests


def guard_joins(blocks):
    """Find joins which remain shared after folding short-circuit tests."""
    branches = {b.name: _edges(b.ops[-1]) for b in blocks}
    uses = Counter(v for b in blocks for op in b.ops for v in op.args)
    pure = {
        v
        for b in blocks
        for op in b.ops
        if op.name.startswith("arith.") or op.name == "memref.load"
        for v in op.res
        if uses[v] == 1
    }
    _contract({b.name: b for b in blocks}, branches, pure, ())
    incoming = Counter(e.target for edges in branches.values() for e in edges)
    return {name for name, count in incoming.items() if count > 1}


def _fallthrough(blocks, branches, after):
    """Place an unconditional predecessor immediately before a shared switch case."""
    incoming = Counter(e.target for edges in branches.values() for e in edges)
    fall = set()
    for name, joins in after.items():
        if blocks[name].ops[-1].name != "cf.switch":
            continue
        edges = branches[name]
        direct = {e.target: e for e in edges if not e.indices}
        for edge in list(edges):
            source = edge.target
            if incoming[source] != 1 or len(branches[source]) != 1:
                continue
            (end,) = branches[source]
            target = end.target
            if end.op.name != "cf.br" or end.indices or source in joins:
                continue
            if target not in direct or target not in joins or incoming[target] != 2:
                continue
            if len(blocks[target].ops) == 1 and blocks[target].ops[0].name == "func.return":
                continue
            edges.remove(edge)
            edges.insert(edges.index(direct[target]), edge)
            joins.remove(target)
            fall.add(source)
    return fall


def _tree(blocks, structured, copied, inline, guardable):
    by_name = {b.name: b for b in blocks}
    entry = blocks[0].name
    branches = {b.name: _edges(b.ops[-1]) for b in blocks}
    tests = _contract(by_name, branches, inline, guardable) if structured else {}
    order, loops, after = _layout(blocks, branches)
    fall = _fallthrough(by_name, branches, after) if structured else set()
    if not structured:
        after, loops = {entry: order[1:]}, {}
    placed = {entry, *(n for group in after.values() for n in group)}
    root = []
    pending = [(entry, root)]
    while pending:
        name, seq = pending.pop()
        placed.add(name)
        block = by_name[name]
        children = after.get(name, ())
        seq.append(_Region("label", value=name))
        if name in loops:
            inside = [n for n in children if n in loops[name]]
            outside = [n for n in children if n not in loops[name]]
            pending.extend((n, seq) for n in reversed(outside))
            body = []
            latches = [by_name[n].ops[-1] for n in loops[name] if name in by_name[n].ops[-1].succs]
            origin = latches[0] if len(latches) == 1 else block.ops[-1]
            seq.append(_Region("loop", origin, value=name, children=[body]))
            children, seq = inside, body
        pending.extend((n, seq) for n in reversed(children))
        seq.append(_Region("block", value=block))
        op = block.ops[-1]
        edges = branches[name]
        terms = tests.get(name, ())
        for child, _, _ in terms[1:]:
            seq.append(_Region("block", value=child))
        if name in fall:
            seq.append(_Region("fallthrough", op))
            continue
        if not edges:
            if op.name != "func.return":
                raise ValueError(f"unsupported terminator {op.name}")
            seq.append(_Region("return", op))
            continue
        if len(edges) == 1:
            if op.name in ("cf.switch", "cf.cond_br"):
                seq.append(_Region("discard", op))
            arms = [seq]
        else:
            arms = [[] for _ in edges]
            if op.name == "cf.cond_br":
                seq.append(_Region("if", op, value=terms, children=arms))
            elif op.types[0][0] == "i1" and len(edges) == 2 and len(edges[1].labels) == 1:
                # The non-default edge tests the sole named boolean value.
                seq.append(_Region("if", op, children=arms[::-1] if edges[1].labels[0] else arms))
            else:
                seq.append(_Region("switch", op, value=[e.labels for e in edges], children=arms))
        for (op, target, indices, _), arm in zip(edges, arms):
            if indices and (copied is None or copied(target, indices, op)):
                arm.append(_Region("copy", op, value=(target, indices)))
            if target in placed:
                arm.append(_Region("goto", op, value=target))
            else:
                pending.append((target, arm))
    return root


def _frames(root):
    pending = [root]
    while pending:
        seq = pending.pop()
        yield seq
        for stmt in seq:
            pending.extend(stmt.children)


def _common_exit(root):
    """Forward the single destination shared by every exiting switch or loop arm."""
    jumps = {}
    for seq in reversed(list(_frames(root))):
        out = []
        exits = {}
        labels = set()
        for stmt in seq:
            out.append(stmt)
            if stmt.kind == "label":
                labels.add(stmt.value)
            if stmt.kind == "goto":
                exits[stmt.value] = stmt
            if stmt.children:
                outward = {}
                for arm in stmt.children:
                    outward.update(jumps.pop(id(arm)))
                if stmt.kind == "loop":
                    outward.pop(stmt.value, None)
                if stmt.kind in ("loop", "switch") and len(outward) == 1:
                    target, jump = next(iter(outward.items()))
                    out.append(_Region("goto", jump.op, value=target))
                exits.update(outward)
        for name in labels:
            exits.pop(name, None)
        jumps[id(seq)] = exits
        seq[:] = out


def _resolve(root, returns):
    """Convert explicit edges to fall-through and innermost structured exits."""
    pending = [(root, None, None, None)]
    while pending:
        seq, follow, head, leave = pending.pop()
        for i in range(len(seq) - 1, -1, -1):
            stmt = seq[i]
            if stmt.kind == "label":
                follow = stmt.value
                continue
            if stmt.kind == "goto":
                if stmt.value in returns:
                    stmt.kind = "return"
                    stmt.op = returns[stmt.value]
                elif stmt.value == follow:
                    del seq[i]
                elif stmt.value == head:
                    stmt.kind = "continue"
                elif stmt.value == leave:
                    stmt.kind = "break"
                follow = stmt.value
                continue
            if stmt.kind == "loop":
                pending.append((stmt.children[0], stmt.value, stmt.value, follow))
            elif stmt.kind == "switch":
                pending.extend((arm, None, head, follow) for arm in stmt.children)
            elif stmt.kind == "if":
                pending.extend((arm, follow, head, leave) for arm in stmt.children)
            follow = None


def _ends(arm):
    return arm and arm[-1].kind in ("return", "goto", "break", "continue")


def _copy_key(stmt):
    target, indices = stmt.value
    return target, tuple(stmt.op.args[i] for i in indices)


def _same_copy(a, b, copied):
    if b.kind != "copy" or a.value[0] != b.value[0]:
        return False
    if _copy_key(a) == _copy_key(b):
        return True
    if copied is None:
        return False
    assignments = copied(*a.value, a.op)
    return None not in assignments.values() and assignments == copied(*b.value, b.op)


def _loop_exits(loop):
    """The breaks governed by this loop, excluding nested switches and loops."""
    pending = list(loop.children)
    while pending:
        seq = pending.pop()
        for index, stmt in enumerate(seq):
            if stmt.kind in ("if", "unless"):
                pending.extend(stmt.children)
            elif stmt.kind == "break":
                yield seq, index


def _shared_copy(yes, no, copied):
    """Sink a parallel assignment shared by the arms or all normal loop exits."""
    if not yes or not no:
        return None
    if yes[-1].kind != "copy":
        yes, no = no, yes
    if yes[-1].kind != "copy":
        return None
    if _same_copy(yes[-1], no[-1], copied):
        no.pop()
        return yes.pop()
    if no[-1].kind == "loop":
        exits = list(_loop_exits(no[-1]))
        if exits and all(i and _same_copy(yes[-1], seq[i - 1], copied) for seq, i in exits):
            for seq, i in reversed(exits):
                del seq[i - 1]
            return yes.pop()
    return None


def _terminal_guard(yes, no, costs):
    """Prefer the nonbranching arm as a guard when both arms return."""
    if not yes or not no or yes[-1].kind != "return" or no[-1].kind != "return":
        return 0
    return costs[id(no)] - costs[id(yes)] or 1


def _same_exit(left, right):
    if left.kind != right.kind or left.value != right.value:
        return False
    return left.kind != "return" or left.op.args == right.op.args


def _group_returns(stmt):
    """Stack cases which exit through equivalent empty returns."""
    labels, arms = [], []
    shared = None
    for cases, arm in zip(stmt.value, stmt.children):
        if (
            arm
            and arm[-1].kind == "return"
            and not arm[-1].op.args
            and all(
                s.kind == "label" or (s.kind == "block" and len(s.value.ops) == 1) for s in arm[:-1]
            )
        ):
            if shared is not None:
                shared.extend(cases)
                continue
            shared = cases
        labels.append(cases)
        arms.append(arm)
    stmt.value, stmt.children = labels, arms


def _guards(root, copied):
    """Factor a shared jump out of both arms. A leaving arm needs no else."""
    costs = {}
    labels = {s.value for seq in _frames(root) for s in seq if s.kind == "goto"}
    for seq in reversed(list(_frames(root))):
        costs[id(seq)] = sum(
            bool(s.children) + sum(costs[id(arm)] for arm in s.children) for s in seq
        )
        out = []
        for stmt in seq:
            if stmt.kind == "switch":
                _group_returns(stmt)
            if stmt.kind == "if":
                yes, no = stmt.children
                tail = None
                guard = _terminal_guard(yes, no, costs)
                if not guard and _ends(yes) and _ends(no) and _same_exit(yes[-1], no[-1]):
                    tail = yes.pop()
                    no.pop()
                copy = _shared_copy(yes, no, copied)
                for arm in stmt.children:
                    if arm and all(
                        (s.kind == "label" and s.value not in labels)
                        or (s.kind == "block" and len(s.value.ops) == 1)
                        for s in arm
                    ):
                        arm.clear()
                if not yes or (_ends(no) and not _ends(yes)) or guard < 0:
                    stmt.kind = "unless"
                    yes, no = no, yes
                    stmt.children = [yes, no]
                if yes:
                    out.append(stmt)
                    if no and _ends(yes):
                        out.extend(no)
                        stmt.children[1] = []
                if not yes:
                    out.append(_Region("discard", stmt.op, value=stmt.value))
                if copy:
                    out.append(copy)
                if tail:
                    out.append(tail)
            else:
                out.append(stmt)
        seq[:] = out


def _forget_wrapped(jumps, begin):
    for refs in jumps.values():
        while refs and refs[-1][0] >= begin:
            refs.pop()


def _guard_suffix(out, begin, jump):
    """Move the remaining statements into the arm bypassed by a single forward jump."""
    guard = out[begin]
    if guard.kind not in ("if", "unless"):
        return False
    yes, no = guard.children
    if not yes or yes[-1] is not jump or (not no and begin + 1 == len(out)):
        return False
    yes.pop()
    no.extend(out[begin + 1 :])
    del out[begin + 1 :]
    if not yes:
        guard.kind = "unless" if guard.kind == "if" else "if"
        guard.children = [no, yes]
    return True


def _wrap_exits(out, local, jumps):
    begin, first = local[0]
    if len(local) != 1 or not _guard_suffix(out, begin, first):
        for _, jump in local:
            jump.kind = "break"
        out[begin:] = [_Region("once", first.op, children=[out[begin:]])]
    _forget_wrapped(jumps, begin)


def _early_exits(root):
    """Use a single-pass block for forward exits without intercepting outer jumps."""
    exits = {}
    for seq in reversed(list(_frames(root))):
        jumps = defaultdict(list)
        floor = 0
        continues = False
        out = []
        for stmt in seq:
            if stmt.kind == "label":
                reached = jumps.pop(stmt.value, [])
                local = [(i, j) for i, j in reached if i >= floor]
                if local:
                    _wrap_exits(out, local, jumps)
            if stmt.kind in ("continue", "break"):
                continues |= stmt.kind == "continue"
                floor = len(out) + 1
            elif stmt.kind == "goto":
                jumps[stmt.value].append((len(out), stmt))
            elif stmt.kind in ("if", "unless"):
                for arm in stmt.children:
                    blocked, outer_continue, found = exits.pop(id(arm))
                    continues |= outer_continue
                    if blocked:
                        floor = len(out) + 1
                    for jump in found:
                        jumps[jump.value].append((len(out), jump))
            else:
                for child in stmt.children:
                    _, outer_continue, _ = exits.pop(id(child))
                    if outer_continue and stmt.kind == "switch":
                        continues = True
                        floor = len(out) + 1
            out.append(stmt)
        seq[:] = out
        exits[id(seq)] = (
            floor,
            continues,
            [j for refs in jumps.values() for i, j in refs if i >= floor],
        )


def _expression_prefix(arm, inline, targets):
    return all(
        (s.kind == "label" and s.value not in targets)
        or (s.kind == "block" and _expression_block(s.value, inline))
        for s in arm[:-1]
    )


def _select(arms, copied, inline, targets):
    """Identify single assignments to the same slot on both paths to a join."""
    if copied is None:
        return False
    destinations = []
    for arm in arms:
        if not arm or arm[-1].kind != "copy":
            return False
        if not _expression_prefix(arm, inline, targets):
            return False
        assignments = copied(*arm[-1].value, arm[-1].op)
        if len(assignments) != 1:
            return False
        destinations.append(next(iter(assignments)))
    return destinations[0] if destinations[0] == destinations[1] else None


def schedule(blocks, structured, *, copied=None, inline=(), guardable=()):
    """Yield (depth, action, value, terminator) without recursing down a deep CFG."""
    root = _tree(blocks, structured, copied, inline, guardable)
    fallthrough = []
    returns = {
        b.name: b.ops[0]
        for b in blocks
        if len(b.ops) == 1 and b.ops[0].name == "func.return" and not b.ops[0].args
    }
    if structured:
        _common_exit(root)
    _resolve(root, returns if structured else {})
    _guards(root, copied)
    if structured:
        _early_exits(root)
        for stmt in reversed(root.copy()):
            if stmt.kind == "label" or (stmt.kind == "block" and len(stmt.value.ops) == 1):
                continue
            if stmt.kind != "return" or stmt.op.args:
                break
            fallthrough.append(stmt.op.where)
            root.remove(stmt)
    targets = {s.value for seq in _frames(root) for s in seq if s.kind == "goto"}
    pending = [(1, root)]
    while pending:
        task = pending.pop()
        if len(task) == 4:
            yield task
            continue
        depth, seq = task
        if isinstance(seq, list):
            pending.extend((depth, s) for s in reversed(seq))
            continue
        kind, value, op = seq.kind, seq.value, seq.op
        if kind in ("label", "fallthrough"):
            continue
        if kind in ("loop", "once"):
            yield depth, "line", "for (;;) {" if kind == "loop" else "do {", op
            pending.append((depth, "line", "}" if kind == "loop" else "} while (0);", None))
            pending.append((depth + 1, seq.children[0]))
        elif kind == "switch":
            yield depth, "switch", None, op
            pending.append((depth, "line", "}", op))
            for labels, arm in reversed(list(zip(value, seq.children))):
                close = "} /* fall through */" if arm and arm[-1].kind == "fallthrough" else "}"
                pending.append((depth, "line", close, op))
                pending.append((depth + 1, arm))
                pending.append((depth, "case", labels[-1], op))
                for label in reversed(labels[:-1]):
                    pending.append((depth, "case_label", label, op))
        elif kind in ("if", "unless", "else_if", "else_unless"):
            yes, no = seq.children
            if not yes:
                continue
            if (
                structured
                and not value
                and kind in ("if", "unless")
                and (slot := _select(seq.children, copied, inline, targets))
            ):
                left, right = (yes, no) if kind == "if" else (no, yes)
                pending.append((depth, "select", (slot, left[-1], right[-1]), op))
                pending.append((depth, right[:-1]))
                pending.append((depth, left[:-1]))
                continue
            yield depth, kind, value, op
            if no and _ends(yes):
                pending.append((depth, no))
                no = []
            if (
                no
                and no[-1].kind in ("if", "unless")
                and not no[-1].value
                and _expression_prefix(no, inline, targets)
            ):
                no[-1].kind = "else_" + no[-1].kind
                pending.append((depth, no))
                pending.append((depth + 1, yes))
                continue
            pending.append((depth, "line", "}", op))
            if no:
                pending.append((depth + 1, no))
                pending.append((depth, "line", "} else {", op))
            pending.append((depth + 1, yes))
        elif kind in ("continue", "break"):
            yield depth, "line", kind + ";", op
        else:
            yield depth, kind, value, op
    if fallthrough:
        yield 0, "implicit_return", tuple(dict.fromkeys(fallthrough)), None
