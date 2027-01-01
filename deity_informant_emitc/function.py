"""SSA values, simultaneous edge copies and structured C99 statements."""

from collections import defaultdict

from .arithmetic import ctype, expression, fold_bounds, sign_test
from . import semantics
from .control import schedule
from .expressions import cast, condition, constant, primary, select
from .tails import common_arms
from .induction import counted
from .lifetime import coalesce, constant_arguments, expanded, expressions, forwarded, guarded


class Function:
    def __init__(self, module, op, ret, record_indices=()):
        self.module = module
        self.op = op
        self.ret = ret
        self.blocks = op.regions[0]
        self.by_name = {b.name: b for b in self.blocks}
        self.shared, defaults = common_arms(self.by_name) if module.options.structured else ({}, ())
        self.blocks = list(self.by_name.values())
        self.labels = {b.name: f"block{i}" for i, b in enumerate(self.blocks)}
        self.locals = {}
        self.serial = 0
        self.values = {}
        self.origins = {}
        self.uses = defaultdict(list)
        self.local_defs = set()
        self.zeros = set()
        self.constants = {}
        self.foldable = set()
        self.shifts = {}
        self.name = op.prop("sym_name")
        literals = {o.res[0]: o for b in self.blocks for o in b.ops if o.name == "arith.constant"}
        extensions = {o.res[0]: o for b in self.blocks for o in b.ops if o.name == "arith.extui"}
        self.literals = (
            constant_arguments(self.blocks, self.by_name, literals) if module.options.inline else {}
        )
        for value in defaults:
            self.literals.pop(value, None)
        literals.update(self.literals)
        selectors = set()
        for b in self.blocks:
            for inst in b.ops:
                if inst.name == "arith.cmpi":
                    fold_bounds(inst, literals, extensions)
                if (
                    module.indexed
                    and inst.name == "func.call"
                    and inst.prop("callee")[1:] in module.indexed
                ):
                    selectors.add(inst.args[0])
                for v in inst.args:
                    self.uses[v].append(inst)
        self.forwarded = forwarded(self.blocks, self.uses) if module.options.inline else {}
        self.inline = (
            expressions(self.blocks, self.uses, self.forwarded, module)
            if module.options.inline
            else set()
        )
        # Macro arguments lack the implicit byte conversion of a function parameter.
        self.inline.difference_update(selectors)
        operands = expanded(self.blocks, self.inline, self.forwarded)
        self.operands = operands
        owners = {v: b for b in self.blocks for op in b.ops for v in op.res}
        self.crossing = {
            a
            for b in self.blocks
            for op in b.ops
            for arg in op.args
            for a in operands.get(arg, (arg,))
            if owners.get(a) is not b
        }
        for b in self.blocks:
            for i, (v, t) in enumerate(b.args):
                if b is self.blocks[0]:
                    name = f"{module.prefix}arg{i}"
                elif v in self.literals:
                    self.foldable.add(v)
                    name = expression(self.literals[v], [])
                    self.origins[v] = (self.literals[v].where,)
                elif self.uses[v]:
                    name = self.temp(ctype(t))
                else:
                    continue
                self.values[v] = name
            for inst in b.ops[:-1]:
                self.bind(inst)
        self.guardable = guarded(self.blocks, self.inline | self.forwarded.keys(), self.uses)
        if module.options.inline:
            reserved = {
                first.res[0] for first, last, _ in self.guardable.values() if first is not last
            }
            reserved.update(
                inst.args[0]
                for b in self.blocks
                for inst in b.ops
                if inst.name == "arith.addi" and inst.res[0] in self.inline
                for user in self.uses[inst.res[0]]
                for name in user.succs
                if any(v == inst.args[0] for v, _ in self.by_name[name].args)
            )
            aliases = coalesce(self, reserved | selectors)
            for v, name in self.values.items():
                self.values[v] = aliases.get(name, name)
            for name, group in aliases.items():
                self.local_defs.discard(group)
                del self.locals[name]

        self.addresses = semantics.address_uses(self.blocks, module.semantics)
        self.offsets = semantics.offsets(self)
        self.updates = semantics.updates(self) if self.inline else {}
        self.record_indices = record_indices
        self.lines = []
        self.used_labels = set()
        self.conditional = {}
        self.saved = None

    def temp(self, typ):
        name = f"{self.module.prefix}v{self.serial}"
        self.serial += 1
        self.locals[name] = typ
        return name

    def definition(self, op, typ):
        name = self.temp(typ)
        if not self.crossing.intersection(op.res) and all(
            user.parent is op.parent for v in op.res for user in self.uses[v]
        ):
            self.local_defs.add(name)
        return name

    def bind(self, op):
        if op.name == "memref.get_global":
            self.values[op.res[0]] = op.prop("name")[1:]
            self.origins[op.res[0]] = (op.where,)
            return
        if op.res and not any(self.uses[v] for v in op.res):
            return
        if op.name == "func.call" and len(op.res) > 1:
            name = self.definition(op, self.module.return_type(tuple(op.types[1])))
            for i, v in enumerate(op.res):
                self.values[v] = f"{name}.field{i}"
            return
        for v, typ in zip(op.res, op.types[1], strict=True):
            ctype(typ)
            if op.name in ("arith.constant", "ub.poison"):
                self.foldable.add(v)
                if op.name == "ub.poison":
                    self.module.diagnostics.append(f"{self.name}: refined {typ} poison to zero")
                    self.values[v] = f"(({ctype(typ)})0)"
                else:
                    self.values[v] = expression(op, [])
                    if self.module.options.structured:
                        self.constants[v] = op.int_prop("value")
                    if typ == "index" and 0 <= op.int_prop("value") <= 65535:
                        if not op.int_prop("value"):
                            self.zeros.add(v)
                        if all(u.name.startswith("memref.") for u in self.uses[v]):
                            self.values[v] = str(op.int_prop("value"))
                self.origins[v] = (*op.record_origins, op.where)
            elif v in self.forwarded:
                self.origins[v] = (op.where,)
            elif v not in self.inline:
                self.values[v] = self.definition(op, ctype(typ))

    def line(self, depth, text, op=None, origins=()):
        if op is not None:
            origins = (*origins, op.where)
        self.lines.append(("    " * depth + text, origins))

    def locations(self, op):
        origins = (loc for v in op.args for loc in self.origins.get(v, ()))
        return tuple(dict.fromkeys((*origins, *op.record_origins, *self.shared.get(op, ()))))

    def converted(self, op):
        """Can the enclosing C assignment, parameter or return perform this conversion?"""
        v = op.res[0]
        if v not in self.inline:
            return True
        if len(self.uses[v]) != 1:
            return all(
                u.name == "func.call"
                or (
                    u.name == "arith.andi"
                    and op.types[1][0] != "index"
                    and constant(self.values.get(u.args[1])) is not None
                )
                for u in self.uses[v]
            )
        user = self.uses[v][0]
        if user.succs:
            return user.name == "cf.br" or user.args[0] != v
        wrapping = ("arith.addi", "arith.subi", "arith.muli", "arith.shli")
        if op.name in wrapping or op.name == "arith.trunci":
            if user.name == "arith.trunci":
                return True
            if user.name == "arith.andi" and op.types[1][0] != "index":
                mask = self.values.get(user.args[1 if user.args[0] == v else 0])
                return constant(mask) is not None
        if op.name in wrapping and user.name in wrapping:
            if user.name == "arith.shli" and user.args[1] == v:
                return False
            return op.types[1][0] not in ("i1", "i8")
        if user.name == "memref.store" and user.args[0] == v:
            return True
        if op.name == "arith.index_castui" and op.types[0][0] in ("i1", "i8", "i16"):
            return user.name.startswith("memref.")
        return user.name in ("func.return", "func.call")

    def statement(self, d, op):
        if op.name in ("arith.constant", "ub.poison", "memref.get_global"):
            return
        if op.res and op.res[0] in self.forwarded:
            v = op.res[0]
            if op.args[0] in self.foldable:
                self.foldable.add(v)
            self.values[v] = self.values[op.args[0]]
            self.origins[v] = (*self.locations(op), op.where)
            return
        args = [self.values[a] for a in op.args]
        origins = self.locations(op)
        if self.addresses and op.name in ("func.call", "arith.addi"):
            semantics.named_operands(self, op, args)
        if op in self.updates:
            if not self.updates[op]:
                return
            symbol, store = self.updates[op]
            rhs = symbol + args[0]
            if op.res[0] in self.inline:
                self.values[op.res[0]] = rhs
                self.line(d, rhs + ";", store, (*origins, op.where))
                return
            origins = (*origins, store.where)
        elif op.name.startswith("arith."):
            # C compilers diagnose implicit narrowing of folded constants.
            foldable = all(v in self.foldable for v in op.args)
            if foldable and op.res[0] in self.inline:
                self.foldable.add(op.res[0])
            converted = not foldable and self.converted(op)
            rhs = expression(op, [primary(arg) for arg in args], converted=converted)
            if (
                op.name == "arith.shli"
                and op.res[0] in self.inline
                and op.args[1] in self.constants
            ):
                self.shifts[op.res[0]] = args[0], self.constants[op.args[1]]
            elif op.name == "arith.cmpi":
                rhs = sign_test(op, self.values, self.constants, self.shifts) or rhs
        elif op.name == "func.call":
            callee = op.prop("callee")[1:]
            if callee in self.module.indexed:
                callee = self.module.indexed[callee][0]
                if op.args[0] in self.foldable and op.res[0] in self.inline:
                    self.foldable.add(op.res[0])
                if not self.uses[op.res[0]]:
                    callee = "(void)" + callee
            rhs = f"{callee}({', '.join(args)})"
        elif op.name in ("memref.load", "memref.store"):
            store = op.name == "memref.store"
            array, *indices = args[int(store) :]
            if array not in self.module.globals:
                raise ValueError("expected a global memory reference")
            if (
                not store
                and array in self.module.constants
                and array in self.module.scalars
                and op.res[0] in self.inline
            ):
                self.foldable.add(op.res[0])
            rhs = semantics.access(self, op, array, indices)
            if store:
                rhs = f"{rhs} = {args[0]}"
        else:
            raise ValueError(f"unsupported operation {op.name}")
        if op in self.conditional:
            first, last, test = self.conditional[op]
            value = first.res[0]
            if op is first:
                self.saved = self.values[value]
                if first is last:
                    rhs = f"{self.saved} = {rhs}"
                else:
                    self.local_defs.add(self.saved)
                self.values[value] = f"({rhs})"
            elif op is last:
                self.values[value] = f"({rhs})"
            else:
                self.values[value] = self.saved
            if op is not test:
                self.origins[value] = (*origins, op.where)
                return
        if op.res:
            first = op.res[0]
            if first in self.inline:
                self.values[first] = rhs
                self.origins[first] = (*origins, op.where)
                return
            if any(self.uses[r] for r in op.res):
                lhs = self.values[first].partition(".")[0]
                if lhs in self.local_defs:
                    lhs = f"{self.locals[lhs]} {lhs}"
                rhs = f"{lhs} = {rhs}"
            elif op.name != "func.call":
                rhs = f"(void)({rhs})"
        self.line(d, rhs + ";", op, origins)

    def transfers(self, target, indices, op):
        """The parallel assignment left after storage coalescing."""
        copies = {}
        for (v, _), index in zip(self.by_name[target].args, indices, strict=True):
            if not self.uses[v] or v in self.literals:
                continue
            dst, src = self.values[v], self.values.get(op.args[index])
            if src != dst:
                copies[dst] = src
        return copies

    def copies(self, d, target, indices, op):
        """Schedule sinks first, preserving a cycle's first overwritten source."""
        copies = self.transfers(target, indices, op)
        while copies:
            sources = set(copies.values())
            ready = [v for v in copies if v not in sources]
            if not ready:
                dst = next(iter(copies))
                typ = next(t for v, t in self.by_name[target].args if self.values.get(v) == dst)
                tmp = self.temp(ctype(typ))
                self.line(d, f"{tmp} = {dst};", op)
                copies = {k: tmp if v == dst else v for k, v in copies.items()}
                continue
            for dst in ready:
                self.line(d, f"{dst} = {copies.pop(dst)};", op, self.locations(op))

    def action(self, d, kind, value, op):
        if kind == "line" and value in ("do {", "for (;;) {"):
            self.line(d, value, op)
            return
        if kind == "induction":
            self.line(d, value[0], origins=value[1])
            return
        if kind == "block":
            self.lines.append((None, value.name))
            for inst in value.ops[:-1]:
                self.statement(d, inst)
            return
        if kind == "copy":
            self.copies(d, *value, op)
            return
        if kind == "select":
            origins = list(self.locations(op))
            choices = []
            dst, *edges = value
            args = self.by_name[edges[0].value[0]].args
            typ = next(ctype(t) for v, t in args if self.values.get(v) == dst)
            for edge in edges:
                src = self.transfers(*edge.value, edge.op).get(dst, dst)
                src = primary(src)
                choices.append(cast(typ, src) if src.op in ("+", "-", "*", "<<", ">>") else src)
                origins.extend((*self.locations(edge.op), edge.op.where))
            choice = select(self.values[op.args[0]], choices[0], choices[1])
            self.line(
                d,
                f"{dst} = {choice};",
                op,
                tuple(dict.fromkeys(origins)),
            )
            return
        if kind == "goto":
            self.used_labels.add(value)
            value = f"goto {self.labels[value]};"
        elif kind == "post":
            cond = condition(self.values[op.args[0]], value)
            value = f"}} while ({cond});"
        elif kind == "discard" and not value:
            value = f"(void)({self.values[op.args[0]]});"
        elif kind == "return":
            args = [self.values[v] for v in op.args]
            if len(args) > 1:
                value = f"return ({self.ret}){{{', '.join(args)}}};"
            else:
                value = f"return {args[0]};" if args else "return;"
        elif kind in ("if", "unless", "discard") and value:
            parts = []
            origins = []
            previous = None
            for block, positive, conjunction in value:
                branch = block.ops[-1]
                test = self.values[branch.args[0]]
                negate = kind == "unless"
                if conjunction is not None:
                    if previous is not None and previous != conjunction:
                        parts = ["(" + "".join(parts) + ")"]
                    previous = conjunction
                    parts.append(" && " if conjunction != negate else " || ")
                term = condition(test, positive == negate)
                parts.append(f"({term})" if term.op == "?" else term)
                origins.extend((*self.locations(branch), branch.where))
            predicate = "".join(parts)
            if kind == "discard":
                self.line(d, f"(void)({predicate});", origins=tuple(dict.fromkeys(origins)))
                return
            if any(block in self.guardable for block, *_ in value[1:]):
                variable = self.temp("bool")
                self.local_defs.add(variable)
                self.line(
                    d, f"bool {variable} = {predicate};", origins=tuple(dict.fromkeys(origins))
                )
                predicate = variable
            self.line(d, f"if ({predicate}) {{", origins=tuple(dict.fromkeys(origins)))
            return
        elif kind in ("if", "switch", "unless", "else_if", "else_unless"):
            chained = kind.startswith("else_")
            kind = kind.removeprefix("else_")
            arg = self.values[op.args[0]]
            if kind != "switch":
                arg = condition(arg, kind == "unless")
                kind = "if"
            value = f"{kind} ({arg}) {{"
            if chained:
                value = "} else " + value
        elif kind in ("case", "case_label"):
            value = "default:" if value is None else f"case {value%(1<<int(op.types[0][0][1:]))}u:"
            if kind == "case":
                value += " {"
        self.line(d, value, op, self.locations(op) if op else ())

    def emit(self, *, inline_hint=False):
        actions = schedule(
            self.blocks,
            self.module.options.structured,
            copied=self.transfers,
            inline=self.inline | self.forwarded.keys(),
            guardable=self.guardable,
        )
        actions = list(actions)
        fallthrough = actions.pop()[2] if actions and actions[-1][1] == "implicit_return" else ()
        actions = list(counted(actions, self))
        for _, kind, terms, _ in actions:
            if kind in ("if", "unless", "discard") and terms:
                for block, *_ in terms[1:]:
                    if group := self.guardable.get(block):
                        self.conditional.update(dict.fromkeys(group, group))
                        self.local_defs.discard(self.values[group[0].res[0]])
        for action in actions:
            self.action(*action)
        static = "static " if self.op.prop("sym_visibility") == "private" else ""
        if inline_hint:
            static = "static inline "
        args = ", ".join(f"{ctype(t)} {self.values[v]}" for v, t in self.blocks[0].args) or "void"
        write = self.module.write
        write("")
        write(f"{static}{self.ret} {self.name}({args}) {{", (self.op.where,))
        declarations = defaultdict(list)
        for var, typ in self.locals.items():
            if var not in self.local_defs:
                declarations[typ].append(var)
        for typ, variables in declarations.items():
            write(f"    {typ} {', '.join(variables)};")
        for v, _ in self.blocks[0].args:
            if not self.uses[v]:
                write(f"    (void){self.values[v]};")
        for text, locations in self.lines:
            if text is not None:
                write(text, locations)
            elif locations in self.used_labels:
                write(self.labels[locations] + ": ;")
        write("}", fallthrough)
