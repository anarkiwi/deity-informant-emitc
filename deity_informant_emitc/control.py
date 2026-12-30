"""Dominator-tree layout, preserving explicit transfers for irreducible edges."""

from collections import Counter, defaultdict

import networkx as nx


def _layout(blocks):
    entry = blocks[0].name
    graph = nx.DiGraph()
    graph.add_nodes_from(b.name for b in blocks)
    graph.add_edges_from((b.name, t) for b in blocks for t in b.ops[-1].succs)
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
        for dst in block.ops[-1].succs:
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

    after = defaultdict(list)
    for node in order[1:]:
        parent = dom[node]
        if node in loops or incoming[node] > 1 or parent in loops and node not in loops[parent]:
            after[parent].append(node)
    return order, loops, after


def schedule(blocks, structured):
    """Yield (depth, action, value, terminator) without recursing down a deep CFG."""
    by_name = {b.name: b for b in blocks}
    entry = blocks[0].name
    order, loops, after = _layout(blocks)
    if not structured:
        after, loops = {entry: order[1:]}, {}
    placed = {entry, *(n for group in after.values() for n in group)}
    pending = [(entry, 1, None, None, None)]
    while pending:
        task = pending.pop()
        if len(task) == 4:
            yield task
            continue
        name, depth, follow, head, leave = task
        block = by_name[name]
        children = after.get(name, ())
        if name in loops:
            inside = [n for n in children if n in loops[name]]
            outside = [n for n in children if n not in loops[name]]
            pending.extend(reversed(_chain(outside, depth, follow, head, leave)))
            pending.append((depth, "line", "}", None))
            yield depth, "line", "for (;;) {", None
            depth += 1
            leave = outside[0] if outside else follow
            children, head, follow = inside, name, name
        pending.extend(reversed(_chain(children, depth, follow, head, leave)))
        nxt = children[0] if children else follow
        yield depth, "block", block, None
        op = block.ops[-1]
        edges = op.edges()
        if not edges:
            if op.name != "func.return":
                raise ValueError(f"unsupported terminator {op.name}")
            yield depth, "return", None, op
            continue
        branch = []
        switch = op.name == "cf.switch"
        if switch:
            branch.append((depth, "switch", None, op))
        conditional = op.name == "cf.cond_br"
        if conditional:
            edges = [e for e in edges if e[0] != nxt or e[1]]
        for i, (target, indices, case) in enumerate(edges):
            d = depth
            if switch:
                branch.append((d, "case", case, op))
                d += 1
            elif conditional:
                if i:
                    branch.append((d, "line", "} else {", op))
                else:
                    branch.append((d, "if" if case else "unless", None, op))
                d += 1
            branch.append((d, "copy", (target, indices), op))
            if target not in placed:
                branch.append((target, d, None if switch else nxt, head, None if switch else leave))
            elif target == nxt:
                if switch:
                    branch.append((d, "line", "break;", op))
            elif target == head:
                branch.append((d, "line", "continue;", op))
            elif target == leave and not switch:
                branch.append((d, "line", "break;", op))
            else:
                branch.append((d, "goto", target, op))
            if switch:
                branch.append((depth, "line", "}", op))
        if switch or conditional and edges:
            branch.append((depth, "line", "}", op))
        pending.extend(reversed(branch))


def _chain(nodes, depth, follow, head, leave):
    return [
        (n, depth, nodes[i + 1] if i + 1 < len(nodes) else follow, head, leave)
        for i, n in enumerate(nodes)
    ]
