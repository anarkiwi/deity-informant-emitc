"""C integer expression fragments with operator binding and promotion information."""

_LEVEL = {
    op: level
    for level, group in enumerate(
        (
            "?",
            "||",
            "&&",
            "|",
            "^",
            "&",
            "== !=",
            "< <= > >=",
            "<< >>",
            "+ -",
            "* %",
            "! cast",
            "atom",
        )
    )
    for op in group.split()
}
_INVERSE = {"==": "!=", "!=": "==", "<": ">=", ">=": "<", "<=": ">", ">": "<="}


class Expr(str):
    """A rendered value, retaining the facts needed by its immediate consumer."""

    __slots__ = ("op", "literal", "unsigned", "comparison")

    def __new__(cls, text, op="atom", *, literal=None, unsigned=False):
        obj = super().__new__(cls, text)
        obj.op = op
        obj.literal = literal
        obj.unsigned = unsigned
        obj.comparison = None
        return obj


def constant(value):
    """The value of an integer literal, if known."""
    return value.literal if isinstance(value, Expr) else None


def primary(value):
    """Non-arithmetic SSA operands are identifiers, postfix or grouped expressions."""
    return value if isinstance(value, Expr) else Expr(value)


def _child(parent, value, right=False):
    """Preserve grouping, including the mixed operators covered by -Wparentheses."""
    op = value.op
    mixed_bits = (
        parent in ("&", "|", "^")
        and op != parent
        and (op in ("+", "-", "&", "|", "^") or op in _INVERSE)
    )
    shift_sum = parent in ("<<", ">>") and op in ("+", "-")
    nested_test = parent in _INVERSE and (op in _INVERSE or op == "!")
    if _LEVEL[op] < _LEVEL[parent] + right or mixed_bits or shift_sum or nested_test:
        return f"({value})"
    return str(value)


def binary(op, left, right):
    a, b = _child(op, left), _child(op, right, True)
    comparison = op in _INVERSE
    unsigned = left.unsigned or (op not in ("<<", ">>") and right.unsigned)
    value = Expr(f"{a} {op} {b}", op, unsigned=not comparison and unsigned)
    if comparison:
        value.comparison = left, right
    return value


def cast(target, value):
    return Expr(
        f"({target}){_child('cast', value)}", "cast", unsigned=target in ("unsigned", "uintmax_t")
    )


def condition(value, negate=False):
    """Render a predicate in truth context, where a nonzero mask can stand alone."""
    value = primary(value)
    if value.comparison:
        a, b = value.comparison
        if value.op in ("==", "!=") and constant(b) == 0 and a.op not in ("?", "*", "<<"):
            negate ^= value.op == "=="
            value = a
        elif negate:
            return binary(_INVERSE[value.op], a, b)
    if negate:
        return Expr("!" + _child("!", value), "!")
    return value


def select(test, yes, no):
    test = condition(test)
    return Expr(
        f"{_child('?', test, True)} ? {yes} : {no}", "?", unsigned=yes.unsigned or no.unsigned
    )
