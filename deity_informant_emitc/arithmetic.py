"""Side-effect-free scalar MLIR integer expressions for C99."""

_WIDTH = {f"i{n}": n for n in (1, 8, 16, 32, 64)}
_TYPES = {typ: f"uint{n}_t" for typ, n in _WIDTH.items()} | {"i1": "bool", "index": "size_t"}
_BINARY = {
    "arith.addi": "+",
    "arith.subi": "-",
    "arith.muli": "*",
    "arith.andi": "&",
    "arith.ori": "|",
    "arith.xori": "^",
}
_PREDICATE = ("==", "!=", "<", "<=", ">", ">=", "<", "<=", ">", ">=")
_MINMAX = {"arith.minsi": 2, "arith.maxsi": 4, "arith.minui": 6, "arith.maxui": 8}


def ctype(typ: str) -> str:
    """C storage type, with index following the target's size_t."""
    if typ not in _TYPES:
        raise ValueError(f"unsupported integer type {typ}")
    return _TYPES[typ]


def _cast(typ, value):
    if typ == "i1":
        return f"((bool)(({value}) & 1u))"
    return f"(({ctype(typ)})({value}))"


def _promote(typ, value):
    """Force unsigned evaluation before operations that may overflow a promoted int."""
    target = "unsigned" if typ in ("i1", "i8", "i16") else "uintmax_t"
    return f"({target}){value}"


def _sign(typ):
    return "(SIZE_MAX ^ (SIZE_MAX >> 1))" if typ == "index" else f"{1 << (_WIDTH[typ] - 1)}u"


def _compare(pred, typ, a, b):
    if not 0 <= pred < len(_PREDICATE):
        raise ValueError(f"invalid integer comparison predicate {pred}")
    if 2 <= pred <= 5:
        sign = _sign(typ)
        a, b = f"({a} ^ {sign})", f"({b} ^ {sign})"
    return f"({a} {_PREDICATE[pred]} {b})"


def _convert(name, src, dst, value):
    if name in ("arith.index_cast", "arith.index_castui"):
        valid = (src == "index") != (dst == "index")
    elif "index" in (src, dst):
        valid = False
    elif name == "arith.trunci":
        valid = _WIDTH[src] > _WIDTH[dst]
    else:
        valid = name in ("arith.extsi", "arith.extui") and _WIDTH[src] < _WIDTH[dst]
    if not valid:
        raise ValueError(f"invalid integer conversion {name} from {src} to {dst}")
    if name in ("arith.extsi", "arith.index_cast"):
        sign = _sign(src)
        value = f"({_promote(dst, value)} ^ {sign}) - {sign}"
    return _cast(dst, value)


def _shift(name, typ, value, count):
    # Oversized shifts produce poison in MLIR. Keep speculative C evaluation defined.
    if typ == "index":
        count = f"({count} % (sizeof(size_t) * CHAR_BIT))"
    else:
        count = f"({count} & {_WIDTH[typ] - 1}u)"
    if name == "arith.shrsi":
        sign = _sign(typ)
        return f"(({value} ^ {sign}) >> {count}) - ({sign} >> {count})"
    if name == "arith.shli":
        return f"{_promote(typ, value)} << {count}"
    return f"{value} >> {count}"


def _property(op, key):
    if op.prop(key) is None:
        raise ValueError(f"missing {key} for {op.name}")
    return op.int_prop(key)


def expression(op, args: list[str]) -> str:
    """Lower typed operands. Min/max reuse operands and shrsi reuses its count."""
    inputs, outputs = op.types
    if len(outputs) != 1 or len(inputs) != len(args):
        raise ValueError(f"invalid signature for {op.name}")
    (dst,) = outputs
    ctype(dst)
    for typ in inputs:
        ctype(typ)
    values = [x if x.isidentifier() else f"({x})" for x in args]
    name = op.name
    if name == "arith.constant" and not args:
        value = _property(op, "value")
        if dst == "index":
            return _cast(dst, f"-(uintmax_t){-value}u" if value < 0 else f"{value}u")
        value %= 1 << _WIDTH[dst]
        if dst == "i1":
            return "true" if value else "false"
        suffix = {"i32": "ul", "i64": "ull"}.get(dst, "u")
        return f"{value}{suffix}"
    if len(args) == 1:
        return _convert(name, inputs[0], dst, values[0])
    if name == "arith.select" and tuple(inputs) == ("i1", dst, dst):
        cond, yes, no = values
        return f"({cond} ? {yes} : {no})"
    if len(args) != 2 or inputs[0] != inputs[1]:
        raise ValueError(f"invalid operands for {name}")
    a, b = values
    if name == "arith.cmpi" and dst == "i1":
        return _compare(_property(op, "predicate"), inputs[0], a, b)
    if inputs[0] != dst:
        raise ValueError(f"invalid result type for {name}")
    if name in _BINARY:
        opchar = _BINARY[name]
        if opchar in ("&", "|", "^"):
            return f"({a} {opchar} {b})"
        if opchar == "*" or dst not in ("i1", "i8"):
            a = _promote(dst, a)
        return _cast(dst, f"{a} {opchar} {b}")
    if name in _MINMAX:
        test = _compare(_MINMAX[name], dst, a, b)
        return f"({test} ? {a} : {b})"
    if name in ("arith.shli", "arith.shrui", "arith.shrsi"):
        return _cast(dst, _shift(name, dst, a, b))
    raise ValueError(f"unsupported integer operation {name}")
