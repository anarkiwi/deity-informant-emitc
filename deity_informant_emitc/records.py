"""Recover typed fields of exact byte layouts before outlining their users."""

from collections import Counter, defaultdict
from dataclasses import replace


def declare(logical, fields, symbol):
    stride = len(fields)
    if stride.bit_count() != 1 or len(set(fields)) != stride:
        raise ValueError(f"invalid record fields for {logical}")
    tag = f"mlir_record_{logical}"
    members = ", ".join(map(symbol, fields))
    return (
        f"struct {tag} {{ uint8_t {members}; }};",
        f"typedef char {tag}_size[sizeof(struct {tag}) == {stride} && "
        f"sizeof(struct {{ uint8_t before; struct {tag} row; }}) == {stride + 1} ? 1 : -1];",
    )


def _selector(index, stride, defs):
    """Prove a residue modulo stride, retaining the original width of each shift."""
    bits = stride.bit_length() - 1
    op = defs.get(index)
    if not op:
        return None
    if op.name == "arith.constant":
        value = op.int_prop("value")
        if value >= 0:
            return op, value % stride, ()
        return None
    if op.name != "arith.index_castui" or op.types[0][0] not in ("i8", "i16"):
        return None
    value = defs.get(op.args[0])
    origins = [op.where]
    base = 0
    if value and value.name == "arith.addi":
        for i, arg in enumerate(value.args):
            literal = defs.get(arg)
            if literal and literal.name == "arith.constant":
                origins.extend((value.where, literal.where))
                base = literal.int_prop("value")
                value = defs.get(value.args[1 - i])
                break
    while value and value.name == "arith.extui":
        origins.append(value.where)
        value = defs.get(value.args[0])
    if not value or value.name != "arith.shli" or value.types[0][0] != "i8" or bits >= 8:
        return None
    amount = defs.get(value.args[1])
    if not amount or amount.name != "arith.constant" or amount.int_prop("value") != bits:
        return None
    if 0 <= base < stride:
        return value, base, (*origins, amount.where)
    return defs[op.args[0]], base % stride, (op.where,)


def _row(source, stride):
    """The quotient of a wrapped byte shift is the selector with its high bits removed."""
    result = f"{source.res[0]}.row{stride}"
    if source.name == "arith.constant":
        row = source.int_prop("value") // stride
        return [replace(source, res=[result], props=f"value = {row} : index")]
    bits = stride.bit_length() - 1
    typ = source.types[1][0]
    if source.name == "arith.shli":
        opcode, arg, literal = "arith.andi", source.args[0], 255 >> bits
    else:
        opcode, arg, literal = "arith.shrui", source.res[0], bits

    def make(name, res, args, dest, props=""):
        return replace(
            source, name=name, res=[res], args=args, types=([typ] * len(args), [dest]), props=props
        )

    const, row = result + ".constant", result + ".value"
    return [
        make("arith.constant", const, [], typ, f"value = {literal} : {typ}"),
        make(opcode, row, [arg, const], typ),
        make("arith.index_castui", result, [row], "index"),
    ]


def lower(blocks, records):
    """Lower fields to row operands and return the proven selector and row SSA names."""
    defs = {v: op for block in blocks for op in block.ops for v in op.res}
    rows = {}
    indices = set()
    inserted = defaultdict(list)
    dead = []
    for block in blocks:
        for op in block.ops:
            if op.name not in ("memref.load", "memref.store"):
                continue
            ref = defs.get(op.args[-2])
            if not ref or ref.name != "memref.get_global":
                continue
            record = records.get(ref.prop("name")[1:])
            if not record:
                continue
            fields = record[1]
            index = op.args[-1]
            selected = _selector(index, len(fields), defs)
            if not selected:
                continue
            source, field, op.record_origins = selected
            key = source, len(fields)
            if key not in rows:
                parts = _row(*key)
                rows[key] = parts[-1].res[0]
                inserted[source].extend(parts)
                indices.update(part.res[0] for part in parts)
                if source.name == "arith.shli":
                    indices.add(source.args[0])
            dead.append(index)
            op.args[-1] = rows[key]
            op.record_field = fields[field]
    if not rows:
        return indices
    for block in blocks:
        block.ops = [inst for op in block.ops for inst in (op, *inserted.get(op, ()))]
    refs = Counter(arg for block in blocks for op in block.ops for arg in op.args)
    removed = set()
    while dead:
        value = dead.pop()
        op = defs.get(value)
        if refs[value] or op in removed or not op or not op.name.startswith("arith."):
            continue
        removed.add(op)
        refs.subtract(op.args)
        dead.extend(op.args)
    for block in blocks:
        block.ops = [op for op in block.ops if op not in removed]
    return indices
