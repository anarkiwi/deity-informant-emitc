"""Side-effect-free scalar MLIR integer expressions for C99."""

from .expressions import Expr, binary, cast, constant, primary, select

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


def _cast(typ, value, converted=False):
    if typ == "i1":
        return binary("&", value, Expr("1u", unsigned=True))
    return value if converted else cast(ctype(typ), value)


def _promote(typ, value):
    """Force unsigned evaluation before operations that may overflow a promoted int."""
    if typ in ("i1", "i8", "i16"):
        return value if value.unsigned else cast("unsigned", value)
    return cast("uintmax_t", value)


def _literal(typ, value, *, mask=False):
    suffix = {"i32": "ul", "i64": "ull"}.get(typ, "u")
    text = f"0x{value:02x}" if mask else str(value)
    return Expr(text + suffix, literal=value, unsigned=True)


def _sign(typ):
    if typ == "index":
        return Expr("(SIZE_MAX ^ (SIZE_MAX >> 1))")
    return _literal(typ, 1 << (_WIDTH[typ] - 1), mask=True)


def _outside(literal, typ, other, extensions, *, strict):
    """Whether a literal exceeds the other operand's unsigned upper bound."""
    value = literal.int_prop("value")
    if typ == "index":
        return not strict and value == -1
    value &= (1 << _WIDTH[typ]) - 1
    while other in extensions:
        ext = extensions[other]
        typ, other = ext.types[0][0], ext.args[0]
    maximum = (1 << _WIDTH[typ]) - 1
    return value > maximum if strict else value >= maximum


def fold_bounds(op, literals, extensions):
    """Resolve unsigned comparisons at type limits before scheduling operand uses."""
    pred = op.int_prop("predicate")
    if pred not in (6, 7, 8, 9):
        return
    # Normalize to a < b or a >= b, impossible or certain at the endpoints.
    a, b = op.args if pred in (6, 9) else reversed(op.args)
    typ = op.types[0][0]
    ctype(typ)
    result = pred in (7, 9)
    if b in literals and literals[b].int_prop("value") == 0:
        bound = literals[b]
    elif a in literals and _outside(literals[a], typ, b, extensions, strict=False):
        bound = literals[a]
    elif b in literals and _outside(literals[b], typ, a, extensions, strict=True):
        bound = literals[b]
        result = not result
    else:
        return
    op.record_origins += (bound.where,)
    op.name = "arith.constant"
    op.args = []
    op.props = "value = " + ("true" if result else "false")
    op.types = ((), ("i1",))


def _compare(pred, typ, a, b):
    if not 0 <= pred < len(_PREDICATE):
        raise ValueError(f"invalid integer comparison predicate {pred}")
    if 2 <= pred <= 5:
        sign = _sign(typ)
        a, b = binary("^", a, sign), binary("^", b, sign)
    return binary(_PREDICATE[pred], a, b)


def _convert(name, src, dst, value, converted):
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
    if name == "arith.extui" and dst in ("i8", "i16"):
        return value
    if name in ("arith.extsi", "arith.index_cast"):
        sign = _sign(src)
        value = binary("-", binary("^", _promote(dst, value), sign), sign)
    return _cast(dst, value, converted)


def _shift(name, typ, value, count):
    # Oversized shifts produce poison in MLIR. Keep speculative C evaluation defined.
    if typ == "index":
        count = binary("%", count, Expr("(sizeof(size_t) * CHAR_BIT)"))
    elif constant(count) is not None:
        count = Expr(str(constant(count) % _WIDTH[typ]))
    else:
        count = binary("&", count, _literal(typ, _WIDTH[typ] - 1))
    if name == "arith.shrsi":
        sign = _sign(typ)
        shifted = binary(">>", binary("^", value, sign), count)
        return binary("-", shifted, binary(">>", sign, count))
    if name == "arith.shli":
        return binary("<<", _promote(typ, value), count)
    return binary(">>", value, count)


def _arithmetic(op, typ, a, b):
    if op in ("&", "|", "^"):
        if typ not in ("i1", "index"):
            if constant(a) is not None:
                a = _literal(typ, constant(a), mask=True)
            if constant(b) is not None:
                b = _literal(typ, constant(b), mask=True)
        return binary(op, a, b)
    if typ not in ("index", "i1") and op in ("+", "-"):
        if op == "+" and constant(a) is not None and constant(b) is None:
            a, b = b, a
        modulus = 1 << _WIDTH[typ]
        if constant(b) is not None and constant(b) > modulus // 2:
            op = "-" if op == "+" else "+"
            b = _literal(typ, modulus - constant(b))
    if op == "*" or typ not in ("i1", "i8"):
        if typ not in ("i1", "i8", "i16") or not b.unsigned:
            a = _promote(typ, a)
    return binary(op, a, b)


def _operand(value):
    """Group opaque C fragments supplied by standalone callers."""
    if isinstance(value, Expr) or value.isidentifier():
        return primary(value)
    digits = value.rstrip("ul")
    if digits.isdecimal():
        return Expr(value, literal=int(digits), unsigned="u" in value)
    return Expr(f"({value})")


def _property(op, key):
    if op.prop(key) is None:
        raise ValueError(f"missing {key} for {op.name}")
    return op.int_prop(key)


def expression(op, args: list[str], *, converted=False) -> Expr:
    """Lower typed operands. Min/max reuse operands and shrsi reuses its count."""
    inputs, outputs = op.types
    if len(outputs) != 1 or len(inputs) != len(args):
        raise ValueError(f"invalid signature for {op.name}")
    (dst,) = outputs
    ctype(dst)
    for typ in inputs:
        ctype(typ)
    values = [_operand(x) for x in args]
    name = op.name
    if name == "arith.constant" and not args:
        value = _property(op, "value")
        if dst == "index":
            result = cast("size_t", Expr(f"-(uintmax_t){-value}u" if value < 0 else f"{value}u"))
            result.literal = value
            return result
        value %= 1 << _WIDTH[dst]
        if dst == "i1":
            return Expr("true" if value else "false", literal=value)
        return _literal(dst, value)
    if len(args) == 1:
        return _convert(name, inputs[0], dst, values[0], converted)
    if name == "arith.select" and tuple(inputs) == ("i1", dst, dst):
        test, yes, no = values
        if dst in ("i8", "i16") and yes.unsigned != no.unsigned:
            if yes.op == ">>":
                yes = cast(ctype(dst), yes)
            if no.op == ">>":
                no = cast(ctype(dst), no)
        return select(test, yes, no)
    if len(args) != 2 or inputs[0] != inputs[1]:
        raise ValueError(f"invalid operands for {name}")
    a, b = values
    if name == "arith.cmpi" and dst == "i1":
        return _compare(_property(op, "predicate"), inputs[0], a, b)
    if inputs[0] != dst:
        raise ValueError(f"invalid result type for {name}")
    if name in _BINARY:
        result = _arithmetic(_BINARY[name], dst, a, b)
        return (
            result
            if name in ("arith.andi", "arith.ori", "arith.xori")
            else _cast(dst, result, converted)
        )
    if name in _MINMAX:
        test = _compare(_MINMAX[name], dst, a, b)
        return select(test, a, b)
    if name in ("arith.shli", "arith.shrui", "arith.shrsi"):
        shifted = _shift(name, dst, a, b)
        return shifted if name == "arith.shrui" else _cast(dst, shifted, converted)
    raise ValueError(f"unsupported integer operation {name}")


def sign_test(op, values, constants, shifts):
    """Fold comparisons that separate negative and nonnegative multiples of 2**k."""
    pred = op.int_prop("predicate")
    width = _WIDTH.get(op.types[0][0])
    if not width or pred not in (2, 3, 4, 5):
        return None
    arg, limit = op.args
    if limit not in constants:
        if arg not in constants:
            return None
        limit, arg = arg, limit
        pred = {2: 4, 3: 5, 4: 2, 5: 3}[pred]
    operand, shift = shifts.get(arg, (values[arg], 0))
    cutoff = constants[limit] + (pred in (3, 4))
    if not 0 <= shift < width or not -(1 << shift) < cutoff <= 0:
        return None
    mask = 1 << (width - 1 - shift)
    test = "!=" if pred in (2, 3) else "=="
    typ = op.types[0][0]
    masked = binary("&", primary(operand), _literal(typ, mask, mask=True))
    return binary(test, masked, _literal(typ, 0))
