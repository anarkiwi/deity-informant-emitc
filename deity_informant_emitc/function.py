"""SSA values, simultaneous edge copies and structured C99 statements."""

from collections import defaultdict

from .arithmetic import ctype, expression
from .control import schedule


def _inline(op, v, users):
    if not op.name.startswith("arith.") or len(users) != 1 or users[0].parent is not op.parent:
        return False
    user = users[0]
    if user.succs:
        return user.name != "cf.br" and user.args[0] == v
    return user.name not in (
        "arith.minui",
        "arith.maxui",
        "arith.minsi",
        "arith.maxsi",
        "arith.shrsi",
    )


class Function:
    def __init__(self, module, op, ret):
        self.module = module
        self.op = op
        self.ret = ret
        self.blocks = op.regions[0]
        self.by_name = {b.name: b for b in self.blocks}
        self.labels = {b.name: f"block{i}" for i, b in enumerate(self.blocks)}
        self.locals = {}
        self.values = {}
        self.origins = {}
        self.uses = defaultdict(list)
        self.inline = set()
        self.local_defs = set()
        self.name = op.prop("sym_name")
        self.params = []
        for b in self.blocks:
            for inst in b.ops:
                for v in inst.args:
                    self.uses[v].append(inst)
        for b in self.blocks:
            for i, (v, t) in enumerate(b.args):
                if b is self.blocks[0]:
                    name = f"{module.prefix}arg{i}"
                    self.params.append(f"{ctype(t)} {name}")
                elif self.uses[v]:
                    name = self.temp(ctype(t))
                else:
                    continue
                self.values[v] = name
            for inst in b.ops[:-1]:
                self.bind(inst)
        self.lines = []
        self.used_labels = set()

    def temp(self, typ):
        name = f"{self.module.prefix}v{len(self.locals)}"
        self.locals[name] = typ
        return name

    def definition(self, op, typ):
        name = self.temp(typ)
        if all(user.parent is op.parent for v in op.res for user in self.uses[v]):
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
            users = self.uses[v]
            if op.name in ("arith.constant", "ub.poison"):
                if op.name == "ub.poison":
                    self.module.diagnostics.append(f"{self.name}: refined {typ} poison to zero")
                    self.values[v] = f"(({ctype(typ)})0)"
                else:
                    self.values[v] = expression(op, [])
                self.origins[v] = (op.where,)
            elif self.module.options.inline and _inline(op, v, users):
                self.inline.add(v)
            else:
                self.values[v] = self.definition(op, ctype(typ))

    def line(self, depth, text, op=None, origins=()):
        if op is not None:
            origins = (*origins, op.where)
        self.lines.append(("    " * depth + text, origins))

    def locations(self, op):
        return tuple(dict.fromkeys(loc for v in op.args for loc in self.origins.get(v, ())))

    def statement(self, d, op):
        if op.name in ("arith.constant", "ub.poison", "memref.get_global"):
            return
        args = [self.values[a] for a in op.args]
        origins = self.locations(op)
        if op.name.startswith("arith."):
            rhs = expression(op, args)
        elif op.name == "func.call":
            rhs = f"{op.prop('callee')[1:]}({', '.join(args)})"
        elif op.name in ("memref.load", "memref.store"):
            store = op.name == "memref.store"
            array, *indices = args[int(store) :]
            if array not in self.module.globals:
                raise ValueError("expected a global memory reference")
            rhs = array + "".join(f"[{idx}]" for idx in indices)
            if store:
                rhs = f"{rhs} = {args[0]}"
        else:
            raise ValueError(f"unsupported operation {op.name}")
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

    def copies(self, d, target, indices, op):
        """Schedule sinks first, preserving a cycle's first overwritten source."""
        copies = {}
        for (v, _), index in zip(self.by_name[target].args, indices, strict=True):
            if not self.uses[v]:
                continue
            dst, src = self.values[v], self.values[op.args[index]]
            if src != dst:
                copies[dst] = src
        while copies:
            sources = set(copies.values())
            ready = [v for v in copies if v not in sources]
            if not ready:
                dst = next(iter(copies))
                tmp = self.temp(self.locals[dst])
                self.line(d, f"{tmp} = {dst};", op)
                copies = {k: tmp if v == dst else v for k, v in copies.items()}
                continue
            for dst in ready:
                self.line(d, f"{dst} = {copies.pop(dst)};", op, self.locations(op))

    def action(self, d, kind, value, op):
        if kind == "block":
            self.lines.append((None, value.name))
            for inst in value.ops[:-1]:
                self.statement(d, inst)
            return
        if kind == "copy":
            self.copies(d, *value, op)
            return
        if kind == "goto":
            self.used_labels.add(value)
            value = f"goto {self.labels[value]};"
        elif kind == "return":
            args = [self.values[v] for v in op.args]
            if len(args) > 1:
                value = f"return ({self.ret}){{{', '.join(args)}}};"
            else:
                value = f"return {args[0]};" if args else "return;"
        elif kind in ("if", "switch", "unless"):
            arg = self.values[op.args[0]]
            if op.args[0] not in self.inline:
                arg = f"({arg})"
            value = f"if (!{arg}) {{" if kind == "unless" else f"{kind} {arg} {{"
        elif kind == "case":
            value = "default:" if value is None else f"case {value%(1<<int(op.types[0][0][1:]))}u:"
            value += " {"
        self.line(d, value, op, self.locations(op) if op else ())

    def emit(self):
        for action in schedule(self.blocks, self.module.options.structured):
            self.action(*action)
        static = "static " if self.op.prop("sym_visibility") == "private" else ""
        args = ", ".join(self.params) or "void"
        write = self.module.write
        write("")
        write(f"{static}{self.ret} {self.name}({args}) {{", (self.op.where,))
        for var, typ in self.locals.items():
            if var not in self.local_defs:
                write(f"    {typ} {var};")
        for v, _ in self.blocks[0].args:
            if not self.uses[v]:
                write(f"    (void){self.values[v]};")
        for text, locations in self.lines:
            if text is not None:
                write(text, locations)
            elif locations in self.used_labels:
                write(self.labels[locations] + ": ;")
        write("}")
