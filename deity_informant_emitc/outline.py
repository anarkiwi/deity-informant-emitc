"""Factor crossing forward joins into shared, nonrecursive continuations."""

from dataclasses import replace

import networkx as nx

from .control import guard_joins
from .ir import Block, Op


def _joins(blocks):
    """Close non-postdominating joins under the dominance frontier.

    Split downstream first so every continuation ends in a return. No cycle
    crosses a call boundary, including irreducible control flow.
    """
    entry = blocks[0].name
    graph = nx.DiGraph()
    sink = object()
    for b in blocks:
        graph.add_edges_from((b.name, s) for s in b.ops[-1].succs or [sink])
    if sink not in graph:
        return
    dom = nx.immediate_dominators(graph, entry)
    dom[entry] = entry
    if len(dom) != len(graph):
        return
    post = nx.immediate_dominators(graph.reverse(copy=False), sink)
    dag = nx.condensation(graph)
    order = list(nx.topological_sort(dag))
    selected = set()
    for key in order:
        members = dag.nodes[key]["members"]
        if sink in members or len(members) != 1:
            continue
        (node,) = members
        if node == entry or node not in post or node not in dom or graph.has_edge(node, node):
            continue
        if graph.in_degree(node) > 1 and post.get(dom[node]) != node:
            selected.add(node)
    if not selected:
        return
    selected.intersection_update(guard_joins(blocks))
    frontier = nx.dominance_frontiers(graph, entry)
    good = {sink}
    for k in reversed(order):
        nodes = dag.nodes[k]["members"]
        if len(nodes) != 1:
            continue
        (a,) = nodes
        if a in post and a in dom and not graph.has_edge(a, a) and frontier[a] <= good:
            good.add(a)
    pending = list(selected & good)
    cuts = set()
    while pending:
        target = pending.pop()
        if target not in cuts:
            cuts.add(target)
            pending.extend(frontier[target] - {sink})
    for k in reversed(order):
        yield from dag.nodes[k]["members"] & cuts


class _Captures:
    """Rematerialize literal and address expressions, retaining mutable reads."""

    def __init__(self, constants):
        self.constants = constants
        self.candidates = set()

    def __call__(self, body, source):
        local = {v for b in body for v, _ in b.args}
        local.update(v for b in body for op in b.ops for v in op.res)
        free = dict.fromkeys(v for b in body for op in b.ops for v in op.args if v not in local)
        definitions = {v: op for b in source for op in b.ops for v in op.res}
        types = {v: t for b in source for v, t in b.args}
        types.update((v, t) for b in source for op in b.ops for v, t in zip(op.res, op.types[1]))
        params = {}
        copies = {}
        stack = list(reversed(free))
        while stack:
            v = stack[-1]
            if v in params or v in copies:
                stack.pop()
                continue
            inst = definitions.get(v)
            if not inst or not self._cheap(inst, definitions):
                params[v] = types[v]
                stack.pop()
                continue
            missing = [a for a in inst.args if a not in copies and a not in params]
            if missing:
                stack.extend(reversed(missing))
                continue
            copies[v] = replace(inst, parent=body[0])
            self.candidates.add(inst)
            stack.pop()
        body[0].ops[:0] = copies.values()
        return list(params.items())

    def _cheap(self, op, defs):
        if op.name in (
            "arith.constant",
            "memref.get_global",
            "arith.extui",
            "arith.index_castui",
            "arith.trunci",
        ):
            return True
        if op.name in ("arith.addi", "arith.subi"):
            return any(a in defs and defs[a].name == "arith.constant" for a in op.args)
        if op.name == "memref.load":
            base = defs.get(op.args[0])
            return (
                base is not None
                and base.name == "memref.get_global"
                and base.prop("name")[1:] in self.constants
            )
        return False

    def prune(self, blocks):
        wanted = {v for b in blocks for op in b.ops if op not in self.candidates for v in op.args}
        movable = {op.res[0]: op for b in blocks for op in b.ops if op in self.candidates}
        pending = list(wanted)
        while pending:
            if op := movable.pop(pending.pop(), None):
                pending.extend(op.args)
        remove = set(movable.values())
        if remove:
            for b in blocks:
                b.ops[:] = [op for op in b.ops if op not in remove]


def _redirect(op, target, make):
    """Replace incoming edges to a join by argument-free call sites."""
    sizes = []
    keep = [] if op.name == "cf.br" else [0]
    for i, (dst, indices, _) in enumerate(op.edges()):
        if dst == target:
            args = tuple(op.args[i] for i in indices)
            op.succs[i] = make(op, args)
            sizes.append(0)
        else:
            keep.extend(indices)
            sizes.append(len(indices))
    if len(keep) == len(op.args):
        return
    op.args = [op.args[i] for i in keep]
    op.types = ([op.types[0][i] for i in keep], [])
    if op.name != "cf.br":
        op.properties["operandSegmentSizes"] = f"array<i32: 1, {sizes[0]}, {sum(sizes[1:])}>"
        if op.name == "cf.switch":
            op.properties["case_operand_segments"] = (
                "array<i32: " + ", ".join(map(str, sizes[1:])) + ">"
            )


def _call(block, name, inputs, outputs, where):
    args = [v for v, _ in inputs]
    types = [t for _, t in inputs]
    results = [f"{block.name}.{i}" for i in range(len(outputs))]
    block.ops.append(
        Op(
            "func.call",
            results,
            args,
            f"callee = @{name}",
            [],
            (types, outputs),
            block,
            where=where,
        )
    )
    block.ops.append(Op("func.return", [], results, "", [], (outputs, []), block, where=where))


def _split(blocks, target, name, capture):
    by_name = {b.name: b for b in blocks}
    first = by_name[target]
    active = set()
    queue = [target]
    while queue:
        node = queue.pop()
        if node not in active:
            active.add(node)
            queue.extend(by_name[node].ops[-1].succs)
    body = [first] + [b for b in blocks if b.name in active and b is not first]
    owner = [b for b in blocks if b.name not in active]
    # A shared predicate can survive a downstream cut. Its other callers
    # must retain their target when considering an enclosing continuation.
    if any(dst != target and dst in active for b in owner for dst in b.ops[-1].succs):
        return None
    outputs = next((b.ops[-1].types[0] for b in body if b.ops[-1].name == "func.return"), None)
    if outputs is None:
        return None
    loop = any(target in b.ops[-1].succs for b in body)
    if loop:
        if first.args:
            return None
        pre = Block(f"{target}.entry")
        pre.ops = [Op("cf.br", [], [], "", [], ([], []), pre, succs=[target])]
        body.insert(0, pre)
    inputs = capture(body, owner)
    # Keep a branching predicate at its join so paths converge before the call.
    if not loop and outputs == ["i1"] and not first.args and len(body) > 1:
        site = Block(target)
        _call(site, name, inputs, outputs, first.ops[-1].where)
        first.args = inputs
        blocks[:] = owner + [site]
        return body
    sites = {}
    predecessors = {}
    for block in owner:
        for dst in block.ops[-1].succs:
            predecessors[dst] = block if dst not in predecessors else None
    edges = {
        (b.name, tuple(b.ops[-1].args[i] for i in indices))
        for b in owner
        if target in b.ops[-1].succs
        for dst, indices, _ in b.ops[-1].edges()
        if dst == target
    }
    direct = len(first.ops) == 1 and first.ops[0].name == "func.return"

    def make(term, args):
        source = term.parent
        while (parent := predecessors.get(source.name)) and (parent.name, args) in edges:
            source = parent
        key = source.name, args
        if key in sites:
            return sites[key].name
        block = Block(f"{target}.tail.{len(sites)}")
        if direct:
            values = {var: arg for (var, _), arg in zip(first.args, args, strict=True)}
            end = first.ops[0]
            block.ops.append(replace(end, parent=block, args=[values.get(v, v) for v in end.args]))
        else:
            actuals = [(v, t) for v, (_, t) in zip(args, first.args, strict=True)]
            _call(block, name, actuals + inputs, outputs, term.where)
        sites[key] = block
        return block.name

    for b in owner:
        if target in b.ops[-1].succs:
            _redirect(b.ops[-1], target, make)
    body[0].args += inputs
    blocks[:] = [*owner, *sites.values()]
    return None if direct else body


def _arms(blocks, early=False):
    """Visit nested single-entry arms inside out, without crossing loop headers."""
    entry = blocks[0].name
    graph = nx.DiGraph()
    graph.add_nodes_from(b.name for b in blocks)
    graph.add_edges_from((b.name, s) for b in blocks for s in b.ops[-1].succs)
    dom = nx.immediate_dominators(graph, entry)
    dom[entry] = entry
    frontier = nx.dominance_frontiers(graph, entry)
    tree = nx.DiGraph((parent, n) for n, parent in dom.items() if n != entry)
    if not tree:
        return
    for node in nx.dfs_postorder_nodes(tree, entry):
        if node == entry or not graph.has_edge(dom[node], node):
            continue
        iteration = node in frontier[node]
        switch = graph.out_degree(dom[node]) > 2
        if not iteration and (
            graph.in_degree(node) != 1
            or graph.out_degree(dom[node]) < 2
            or graph[node].keys() & graph[dom[node]].keys()
        ):
            continue
        exits = frontier[node] - {node}
        if early:
            if iteration or len(exits) != 2 or not any(graph.out_degree(e) for e in exits):
                continue
            if any(b.args for b in blocks if b.name in exits):
                continue
            members = nx.descendants(tree, node) | {node}
            if all(graph.out_degree(m) for m in members):
                yield (node, members, sorted(exits)), _fork, switch
            continue
        if len(exits) != 1:
            continue
        (exit_,) = exits
        if not graph.out_degree(exit_) and graph.in_degree(exit_) == 1:
            continue
        members = nx.descendants(tree, node) | {node}
        if all(graph.out_degree(m) for m in members):
            yield (node, members, exit_), _iteration if iteration else _arm, switch


def _iteration(blocks, region, name, capture):
    """A shared loop exit can return the latch predicate on normal iterations."""
    target, members, exit_ = region
    first = next(b for b in blocks if b.name == target)
    body = [first] + [b for b in blocks if b.name in members and b is not first]
    owner = [b for b in blocks if b.name not in members]
    if any(b.name == exit_ and b.args for b in owner):
        return None
    latches = [b for b in body if target in b.ops[-1].succs]
    if len(latches) != 1:
        return None
    latch = latches[0]
    test = latch.ops[-1]
    if test.name != "cf.cond_br" or set(test.succs) != {target, exit_}:
        return None
    if not any(exit_ in b.ops[-1].succs for b in body if b is not latch):
        return None
    outside = {v for b in owner for op in b.ops for v in op.res}
    outside.update(v for b in [first, *owner] for v, _ in b.args)
    updates = [op for op in latch.ops[:-1] if set(op.res).intersection(test.args[1:])]
    if any(op.name not in ("arith.addi", "arith.subi") or set(op.args) - outside for op in updates):
        return None
    if set(test.args[1:]) - outside - {v for op in updates for v in op.res}:
        return None
    if any(
        v in op.res
        for op in updates
        for b in body
        for use in b.ops
        if use is not test
        for v in use.args
    ):
        return None
    latch.ops = [op for op in latch.ops[:-1] if op not in updates]
    latch.ops.append(
        Op("func.return", [], test.args[:1], "", [], (["i1"], []), latch, where=test.where)
    )
    end = Block(exit_)
    value = "true" if test.succs[0] == exit_ else "false"
    end.ops = [
        Op(
            "arith.constant",
            ["done"],
            [],
            f"value = {value}",
            [],
            ([], ["i1"]),
            end,
            where=test.where,
        ),
        Op("func.return", [], ["done"], "", [], (["i1"], []), end, where=test.where),
    ]
    body.append(end)
    inputs = capture(body, owner)
    site = Block(target, first.args)
    _call(site, name, first.args + inputs, ["i1"], test.where)
    condition = site.ops.pop().args
    for op in updates:
        op.parent = site
        site.ops.append(op)
    site.ops.append(replace(test, parent=site, args=condition + test.args[1:]))
    first.args = first.args + inputs
    blocks[:] = owner + [site]
    return body, ["i1"]


def _arm(blocks, region, name, capture):
    target, members, exit_ = region
    by_name = {b.name: b for b in blocks}
    first = by_name[target]
    body = [first] + [b for b in blocks if b.name in members and b is not first]
    owner = [b for b in blocks if b.name not in members]
    inputs = capture(body, owner)
    args = [(f"exit.{i}", t) for i, (_, t) in enumerate(by_name[exit_].args)]
    outputs = [t for _, t in args]
    end = Block(exit_, args)
    where = first.ops[-1].where
    end.ops.append(
        Op("func.return", [], [v for v, _ in args], "", [], (outputs, []), end, where=where)
    )
    for block in body:
        branch = block.ops[-1]
        if branch.name == "cf.br" and branch.succs == [exit_]:
            block.ops[-1] = replace(branch, name="func.return", succs=[])
    if any(exit_ in block.ops[-1].succs for block in body):
        body.append(end)
    site = Block(target, first.args)
    _call(site, name, first.args + inputs, outputs, where)
    site.ops[-1] = replace(site.ops[-1], name="cf.br", succs=[exit_])
    first.args = first.args + inputs
    blocks[:] = owner + [site]
    return body, outputs


def _terminal_arms(blocks, predicate):
    """Separate branching subtrees whose only exit is a return."""
    entry = blocks[0].name
    graph = nx.DiGraph()
    graph.add_nodes_from(b.name for b in blocks)
    graph.add_edges_from((b.name, s) for b in blocks for s in b.ops[-1].succs)
    frontier = nx.dominance_frontiers(graph, entry)
    dom = nx.immediate_dominators(graph, entry)
    for name in nx.dfs_postorder_nodes(graph, entry):
        if name == entry or frontier[name] - {name} or not graph.has_edge(dom[name], name):
            continue
        if graph.in_degree(name) != 1 and not (predicate and name in frontier[name]):
            continue
        parent = dom[name]
        if graph.out_degree(parent) < 2:
            continue
        members = nx.descendants(graph, name) | {name}
        branches = sum(len(b.ops[-1].succs) > 1 for b in blocks if b.name in members)
        effects = sum(
            inst.name in ("memref.store", "func.call")
            for b in blocks
            if b.name in members
            for inst in b.ops
        )
        if branches > 1 or (graph.out_degree(parent) > 2 and effects > 1):
            yield name


def partition(module, op, ret):
    """Emit helpers before callers and preserve their enclosing function identity."""
    blocks = op.regions[0]
    if module.options.outline and module.options.structured and module.options.inline:
        owner = op.prop("sym_name")
        capture = _Captures(() if module.options.preserve_loads else module.constants)
        names = []

        def next_name():
            return f"{module.prefix}{owner}_part{len(names)}"

        def helper(body):
            name = next_name()
            names.append(name)
            props = f'sym_name = "{name}", sym_visibility = "private"'
            return replace(op, props=props, regions=[body])

        arms = []
        for region, split, switch in _arms(blocks):
            if split is _arm:
                _, members, _ = region
                controls = sum(len(b.ops[-1].succs) > 1 for b in blocks if b.name in members)
                effects = sum(
                    inst.name in ("memref.store", "func.call")
                    for b in blocks
                    if b.name in members
                    for inst in b.ops
                )
                if controls < 2 and not ((switch or controls) and effects > 1):
                    continue
            arm = split(blocks, region, next_name(), capture)
            if arm:
                body, outputs = arm
                unit = helper(body)
                if split is _iteration:
                    for reg, cut, _ in _arms(body, early=True):
                        if sum(len(b.ops[-1].succs) > 1 for b in body if b.name in reg[1]) < 2:
                            continue
                        sub, vals = cut(body, reg, next_name(), capture)
                        arms.append((helper(sub), module.return_type(tuple(vals))))
                arms.append((unit, module.return_type(tuple(outputs))))
        units = []
        for func, result in [*arms, (op, ret)]:
            region = func.regions[0]
            for target in _joins(region):
                body = _split(region, target, next_name(), capture)
                if body:
                    units.append((helper(body), result))
            units.append((func, result))
        for func, result in units:
            region = func.regions[0]
            for target in _terminal_arms(region, result == "bool"):
                body = _split(region, target, next_name(), capture)
                if body:
                    yield helper(body), result
            capture.prune(region)
            if func is not op:
                yield func, result
        if names:
            module.pieces[owner] = tuple(names)
    yield op, ret


def _fork(blocks, region, name, capture):
    """Return which argument-free exit a nested loop arm takes."""
    target, members, exits = region
    first = next(b for b in blocks if b.name == target)
    body = [first] + [b for b in blocks if b.name in members and b is not first]
    owner = [b for b in blocks if b.name not in members]
    where = first.ops[-1].where
    used = set()
    for block in body:
        term = block.ops[-1]
        if term.name == "cf.cond_br" and term.succs == exits:
            block.ops[-1] = Op(
                "func.return", [], term.args[:1], "", [], (["i1"], []), block, where=term.where
            )
        else:
            used.update(term.succs)
    for dest, flag in zip(exits, ("true", "false"), strict=True):
        if dest in used:
            end = Block(dest)
            end.ops = [
                Op(
                    "arith.constant",
                    [flag],
                    [],
                    f"value = {flag}",
                    [],
                    ([], ["i1"]),
                    end,
                    where=where,
                ),
                Op("func.return", [], [flag], "", [], (["i1"], []), end, where=where),
            ]
            body.append(end)
    inputs = capture(body, owner)
    site = Block(target, first.args)
    _call(site, name, first.args + inputs, ["i1"], where)
    site.ops[-1] = replace(
        site.ops[-1],
        name="cf.cond_br",
        succs=exits,
        props="operandSegmentSizes = array<i32: 1, 0, 0>",
    )
    first.args = first.args + inputs
    blocks[:] = owner + [site]
    return body, ["i1"]
