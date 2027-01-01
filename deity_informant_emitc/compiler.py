"""C declarations, data definitions and module-level emission."""

from collections import Counter
from dataclasses import dataclass, field
from math import prod

from . import flow, ir, records
from .arithmetic import ctype
from .function import Function
from .outline import partition
from .semantics import Semantics, name_locals

_HEADERS = "#include <stdint.h>\n#include <stdbool.h>\n#include <stddef.h>\n#include <limits.h>\n"
_KEYWORDS = frozenset("""
auto break case char const continue default do double else enum extern float for goto if
inline int long register restrict return short signed sizeof static struct switch typedef
union unsigned void volatile while _Bool _Complex _Imaginary bool true false size_t NULL
ptrdiff_t wchar_t offsetof CHAR_BIT MB_LEN_MAX
""".split())


@dataclass(frozen=True, slots=True)
class Options:
    """Control C layout. Explicit labels remain available for checking structured emission."""

    structured: bool = True
    inline: bool = True
    scalarize: bool = False
    outline: bool = True
    group_state: bool = False
    imported_data: bool = False
    preserve_loads: bool = False
    shared_only: bool = False
    reuse_temporaries: bool = True


@dataclass(frozen=True, slots=True)
class Result:
    source: str
    header: str
    source_map: dict[int, tuple[str, ...]]
    diagnostics: tuple[str, ...]
    pieces: dict[str, tuple[str, ...]] = field(default_factory=dict)


_LIMITS = (
    "CHAR SCHAR UCHAR SHRT USHRT LONG ULONG LLONG ULLONG PTRDIFF SIG_ATOMIC WCHAR WINT".split()
)
#: The names <limits.h> and <stdint.h> define, but for those starting with INT and UINT.
_LIBRARY = {
    "SIZE_MAX",
    *(f"{name}_{end}" for name in _LIMITS for end in ("MIN", "MAX")),
    *(
        f"{sign}int{kind}{width}_t"
        for sign in ("", "u")
        for kind in ("", "_fast", "_least")
        for width in ("8", "16", "32", "64", "ptr", "max")
    ),
}


def _reserved(name):
    """Whether C or its standard headers may define ``name``."""
    macro = name.startswith(("INT", "UINT")) and name not in ("INT", "UINT")
    return macro or name.startswith("_") or name in _KEYWORDS | _LIBRARY


def _symbol(name):
    if not isinstance(name, str) or not (name.isascii() and name.isidentifier()) or _reserved(name):
        raise ValueError(f"unsupported C symbol {name!r}")
    return name


def _memref(typ):
    """The dimensions and element type of a dense static memref, None for another type."""
    if not (typ.startswith("memref<") and typ.endswith(">")):
        return None
    dims, element = [], typ[7:-1]
    while element[:1].isdecimal():
        size, _, element = element.partition("x")
        if not size.isdecimal() or size.startswith("0"):
            return None
        dims.append(int(size))
    if not dims or element != "index" and not (element[:1] == "i" and element[1:].isdecimal()):
        return None
    return dims, element


def _array(op, name, scalar, member=False, record=None):
    typ = op.prop("type")
    shape = _memref(typ)
    if not shape:
        raise ValueError(f"expected dense static memref, got {typ}")
    dims, element = shape
    value = op.prop("initial_value")
    bounds = [] if scalar else (dims if member or value is not None else ["", *dims[1:]])
    decl = ctype(element) + " " + name + "".join(f"[{d}]" for d in bounds)
    if record:
        logical, fields = record
        stride = len(fields)
        if not member or element != "i8" or len(dims) != 1 or dims[0] % stride:
            raise ValueError(f"invalid record storage for {name}")
        dims = [dims[0] // stride, stride]
        decl = f"struct mlir_record_{logical} {logical}[{dims[0]}]"
    if op.prop("constant") is not None:
        decl = "const " + decl
    if value is None:
        return decl, None
    if not value.startswith("dense<"):
        raise ValueError(f"unsupported initializer for {name}")
    vals = op.ints("initial_value")
    if len(vals) != prod(dims):
        raise ValueError(f"invalid element count for {name}")
    if not scalar and not any(vals):
        if record:
            return decl, "{{0}}"
        return decl, "{0}"
    width = None if element == "index" else int(element[1:])
    values = [str(v % (1 << width) if width else v) + ("ULL" if width == 64 else "") for v in vals]
    if scalar:
        return decl, values[0]
    for d in reversed(dims):
        values = ["{" + ", ".join(values[i : i + d]) + "}" for i in range(0, len(values), d)]
    return decl, values[0]


class Module:
    def __init__(self, top, options, semantics):
        self.semantics = semantics
        self.definitions = {}
        self.options = options
        self.lines = [_HEADERS]
        self.header = [_HEADERS]
        self.source_map = {}
        self.diagnostics = []
        self.structs = {}
        self.globals = set()
        self.scalars = set()
        self.constants = set()
        self.members = {}
        self.record_declarations = []
        self.functions = []
        self.indexed = {}
        self.pieces = {}
        ops = top.regions[0][0].ops
        names = set()
        for op in ops:
            if op.name not in ("func.func", "memref.global"):
                raise ValueError(f"unsupported top-level operation {op.name}")
            names.add(_symbol(op.prop("sym_name")))
        self.prefix = "mlir_"
        while any(n.startswith(self.prefix) for n in names):
            self.prefix += "_"
        self.reserved = names | {"mlir_state", "MLIR_STATE_MEMBERS_DEFINED"}
        self.unavailable = self.reserved.union(semantics.views.values())
        for values in semantics.addresses.values():
            self.unavailable.update(values.values())
        for tag, hint in semantics.values.items():
            if not isinstance(tag, str) or not tag:
                raise ValueError(f"invalid value location {tag!r}")
            self.check_local(hint)
        for key, hint in semantics.sinks.items():
            if len(key) not in (2, 3) or not isinstance(key[1], int) or key[1] < 0:
                raise ValueError(f"invalid sink {key!r}")
            self.check_local(hint)
        if semantics.flow:
            for _, address, value in semantics.flow.outputs:
                if min(address, value) < 0 or address == value:
                    raise ValueError("invalid output operands")
        bounds = {}
        for array, offset in semantics.views:
            if not isinstance(offset, int) or offset < 0:
                raise ValueError(f"invalid view of {array} at {offset}")
            bounds[array] = max(offset, bounds.get(array, 0))
        referenced = set()
        for op in ops:
            name = op.prop("sym_name")
            private = op.prop("sym_visibility") == "private"
            if name in semantics.indexed:
                if (
                    op.name != "func.func"
                    or not private
                    or op.regions[0]
                    or op.prop("function_type") != "(i8) -> i16"
                ):
                    raise ValueError(f"expected private indexed declaration (i8) -> i16 for {name}")
                self.indexed[name] = semantics.indexed[name]
                continue
            if op.name == "memref.global":
                shape = _memref(op.prop("type"))
                scalar = options.scalarize and shape and shape[0] == [1]
                if name in bounds:
                    if not shape or len(shape[0]) != 1 or bounds[name] >= shape[0][0]:
                        raise ValueError(f"invalid view of {name} at {bounds[name]}")
                record = semantics.records.get(name)
                if record is not None:
                    logical, fields = record
                    check = f"mlir_record_{logical}_size"
                    if (logical != name and _symbol(logical) in self.reserved) or check in names:
                        raise ValueError(f"conflicting record name {logical!r}")
                    self.record_declarations.extend(records.declare(logical, fields, _symbol))
                    self.reserved.update((logical, check, *fields))
                    self.unavailable.add(check)
                    scalar = False
                if scalar:
                    self.scalars.add(name)
                member = options.group_state and not private and op.prop("constant") is None
                decl, init = _array(op, name, scalar, member, record)
                if member:
                    self.members[name] = (decl, init, op.where)
                elif init is None:
                    if private:
                        raise ValueError(f"missing private initializer for {name}")
                    if not options.imported_data:
                        self.declare("extern " + decl, False)
                else:
                    self.write(
                        ("static " if private else "") + decl + " = " + init + ";", (op.where,)
                    )
                    if not private:
                        self.header.append("extern " + decl + ";")
                self.globals.add(name)
                if op.prop("constant") is not None:
                    self.constants.add(name)
            else:
                args, results = map(ir.type_list, op.prop("function_type").split("->"))
                if name in semantics.parameters:
                    params = semantics.parameters[name]
                    if isinstance(params, str) or len(params) != len(args):
                        raise ValueError(f"incorrect parameter count for {name}")
                    for hint in params:
                        self.check_local(hint)
                ret = self.return_type(tuple(results))
                body = op.regions[0]
                static = private and bool(body)
                params = ", ".join(map(ctype, args)) or "void"
                signature = f"{ret} {name}({params})"
                referenced.update(
                    inst.prop("callee")[1:]
                    for b in body
                    for inst in b.ops
                    if inst.name == "func.call"
                )
                if body and name not in referenced and options.imported_data:
                    if not static:
                        self.header.append(signature + ";")
                else:
                    self.declare(signature, static)
                if body:
                    self.functions.append((op, ret))

        if self.members:
            self._state(names)
        for macro, base, stride, hint in self.indexed.values():
            if (
                not all(
                    isinstance(n, int) and not isinstance(n, bool) and n >= 0
                    for n in (base, stride)
                )
                or base + stride * 255 > 65535
            ):
                raise ValueError(f"invalid indexed range for {macro}")
            self.check_local(hint)
            self.unavailable.add(macro)
            self.define(macro, f"(0x{base:04x}u + (index) * {stride}u)", indexed=True)
        self.pure = {
            op.prop("sym_name")
            for op, _ in self.functions
            if op.prop("sym_visibility") == "private"
            and len(op.regions[0]) == 1
            and all(
                inst.name.startswith("arith.")
                or inst.name in ("memref.load", "func.return")
                or (inst.name == "memref.get_global" and inst.prop("name")[1:] in self.constants)
                for inst in op.regions[0][0].ops
            )
        }

        self.pure.update(self.indexed)

    def check_local(self, name):
        if _symbol(name).startswith(self.prefix):
            raise ValueError(f"conflicting generated name {name!r}")

    def local_role(self, name):
        """An inferred name may coincide with a reserved C token."""
        try:
            self.check_local(name)
        except ValueError:
            return None
        return name

    def define(self, name, value, *, indexed=False):
        value = ("(index) " if indexed else " ") + value
        if name in self.definitions:
            if self.definitions[name] != value:
                raise ValueError(f"ambiguous semantic name {name!r}")
            return
        if (
            _symbol(name) in self.reserved
            or name.startswith(self.prefix)
            or (name.startswith(("block", "field")) and name[5:].isdecimal())
        ):
            raise ValueError(f"conflicting semantic name {name!r}")
        self.definitions[name] = value
        self.write(f"#define {name}{value}")

    def _state(self, names):
        """One public object with a common member order across compilation units."""
        guard = "MLIR_STATE_MEMBERS_DEFINED"
        if names.intersection(("mlir_state", guard)):
            raise ValueError("symbol conflicts with grouped state")
        initialized = {init is not None for _, init, _ in self.members.values()}
        if len(initialized) != 1:
            raise ValueError("grouped state must be declared or defined as a whole")
        if self.options.imported_data and False in initialized:
            return
        fields = [
            f"#ifndef {guard}",
            f"#define {guard}",
            *self.record_declarations,
            "struct mlir_state {",
        ]
        fields.extend(f"    {decl};" for decl, _, _ in self.members.values())
        fields.extend(("};", "#endif"))
        self.lines.extend(fields)
        self.header.extend(fields)
        declaration = "extern struct mlir_state mlir_state;"
        self.header.append(declaration)
        if True in initialized:
            self.write("struct mlir_state mlir_state = {")
            for name, (_, init, loc) in self.members.items():
                if record := self.semantics.records.get(name):
                    name = record[0]
                self.write(f"    .{name} = {init},", (loc,))
            self.write("};")
        else:
            self.write(declaration)

    def declare(self, decl, private):
        self.lines.append(("static " if private else "") + decl + ";")
        if not private:
            self.header.append(decl + ";")

    def return_type(self, types):
        if not types:
            return "void"
        if len(types) == 1:
            return ctype(types[0])
        if types not in self.structs:
            tag = "struct " + self.prefix + "result_" + "_".join(types)
            fields = " ".join(f"{ctype(t)} field{i};" for i, t in enumerate(types))
            self.declare(f"{tag} {{ {fields} }}", False)
            self.structs[types] = tag
        return self.structs[types]

    def write(self, line, locations=()):
        self.lines.append(line)
        if locations:
            self.source_map[len(self.lines) + _HEADERS.count("\n")] = locations

    def _functions(self):
        for op, ret in self.functions:
            indices = (
                records.lower(op.regions[0], self.semantics.records)
                if self.record_declarations
                else ()
            )
            units = list(partition(self, op, ret))
            calls = Counter(
                inst.prop("callee")[1:]
                for part, _ in units
                for block in part.regions[0]
                for inst in block.ops
                if inst.name == "func.call"
            )
            for part, result in units:
                once = part is not op and calls[part.prop("sym_name")] == 1
                yield Function(self, part, result, indices), once

    def result(self):
        parts = self._functions()
        roles = {}
        if self.semantics.flow:
            parts = list(parts)
            roles = flow.resolve([fn for fn, _ in parts], self.semantics)
        for fn, once in parts:
            name_locals(fn, fn.record_indices, roles.get(fn))
            fn.emit(inline_hint=once)
        for name in self.definitions:
            self.write(f"#undef {name}")
        return Result(
            "\n".join(self.lines) + "\n",
            "\n".join(self.header) + "\n",
            self.source_map,
            tuple(self.diagnostics),
            self.pieces,
        )


def emit(
    module: str, *, options: Options = Options(), semantics: Semantics | None = None
) -> Result:
    """Verify a standard MLIR module and return its C99 implementation and declarations."""
    return Module(ir.parse(module), options, semantics or Semantics()).result()
