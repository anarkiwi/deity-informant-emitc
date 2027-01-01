"""Compile integer expressions with strict C99 diagnostics and undefined-behaviour checks."""

import subprocess

import pytest
from test_generic_execution import execute

from deity_informant_emitc.arithmetic import ctype, expression
from deity_informant_emitc.ir import Op


def _op(name, inputs, dst, prop=""):
    return Op(f"arith.{name}", ["r"], list(inputs), prop, [], types=(inputs, [dst]))


def _run(tmp_path, cases):
    lines = [
        "#include <stdint.h>",
        "#include <limits.h>",
        "#include <stddef.h>",
        "#include <stdbool.h>",
        "#include <assert.h>",
        "int main(void) {",
    ]
    for op, args, expected in cases:
        value = expression(op, args)
        lines.append(f"assert(({value}) == ({expected}));")
    lines.append("return 0; }")
    exe = tmp_path / "arithmetic"
    subprocess.run(
        [
            "gcc",
            "-std=c99",
            "-pedantic-errors",
            "-Wall",
            "-Werror",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            "-O2",
            "-x",
            "c",
            "-",
            "-o",
            str(exe),
        ],
        input="\n".join(lines),
        text=True,
        check=True,
        timeout=30,
    )
    subprocess.run([exe], check=True, timeout=10)


def test_integer_operations(tmp_path):
    cases = []
    for name, typ, left, right, want in [
        ("addi", "i1", "true", "true", "false"),
        ("addi", "i8", "253 | 2", "3", "2"),
        ("subi", "i16", "0", "1", "65535"),
        ("muli", "i16", "65535", "65535", "1"),
        ("muli", "i32", "UINT32_MAX", "UINT32_MAX", "1"),
        ("subi", "index", "0", "1", "SIZE_MAX"),
        ("addi", "i64", "UINT64_MAX", "1", "0"),
        ("andi", "i8", "7", "8 | 3", "3"),
        ("ori", "i8", "14", "2 + 1", "15"),
        ("xori", "i8", "4 + 1", "3", "6"),
        ("shli", "i16", "65535", "15", "32768"),
        ("shli", "i32", "1", "31", "2147483648u"),
        ("shrui", "i64", "UINT64_MAX", "63", "1"),
        ("shrsi", "i64", "1ULL << 63", "63", "UINT64_MAX"),
        ("shrsi", "i8", "0x83", "2", "0xe0"),
        ("shrsi", "index", "SIZE_MAX", "3", "SIZE_MAX"),
        ("shrsi", "i8", "0x7f", "2", "31"),
        ("minsi", "i8", "0x80", "2", "128"),
        ("maxsi", "i64", "UINT64_MAX", "0", "0"),
        ("minui", "i8", "0x80", "2", "2"),
        ("maxui", "i64", "UINT64_MAX", "0", "UINT64_MAX"),
    ]:
        cases.append((_op(name, [typ, typ], typ), [left, right], want))
    cases.append((_op("select", ["i1", "i8", "i8"], "i8"), ["0", "2", "3"], "3"))
    _run(tmp_path, cases)


def test_extensions_truncation_and_literals(tmp_path):
    cases = []
    for name, src, dst, arg, want in [
        ("extsi", "i1", "i32", "true", "UINT32_MAX"),
        ("extsi", "i8", "i64", "0xfe", "UINT64_MAX - 1"),
        ("extui", "i8", "i32", "255", "255"),
        ("trunci", "i64", "i1", "2", "false"),
        ("trunci", "i16", "i8", "0x184", "132"),
        ("index_cast", "i8", "index", "0xff", "SIZE_MAX"),
        ("index_castui", "i8", "index", "0xff", "255"),
        ("index_castui", "index", "i8", "SIZE_MAX", "255"),
    ]:
        cases.append((_op(name, [src], dst), [arg], want))
    for typ, value, want in [
        ("i1", "true", "1"),
        ("i1", "false", "0"),
        ("i16", "-1", "65535"),
        ("i64", "-9223372036854775808", "1ULL << 63"),
        ("index", "-1", "SIZE_MAX"),
    ]:
        cases.append((_op("constant", [], typ, f"value = {value} : {typ}"), [], want))
    _run(tmp_path, cases)


def test_inlined_literals_preserve_width_and_poison_is_safe_to_evaluate(tmp_path):
    one = expression(_op("constant", [], "i64", "value = 1 : i64"), [])
    shift = _op("shrui", ["i64", "i64"], "i64")
    _run(tmp_path, [(shift, [one, "63"], "0"), (shift, [one, "64"], "1")])


def test_predicates(tmp_path):
    cases = []
    for a, b, truth in [
        ("0x80", "0x7f", {1, 2, 3, 8, 9}),
        ("1", "1", {0, 3, 5, 7, 9}),
        ("0", "0xff", {1, 4, 5, 6, 7}),
    ]:
        for pred in range(10):
            op = _op("cmpi", ["i8", "i8"], "i1", f"predicate = {pred} : i64")
            cases.append((op, [a, b], int(pred in truth)))
    _run(tmp_path, cases)


@pytest.mark.parametrize(
    "op",
    [
        _op("constant", [], "i8"),
        _op("unsupported", ["i8", "i8"], "i8"),
        _op("extui", ["i16"], "i8"),
        _op("trunci", ["i8"], "i16"),
        _op("index_cast", ["i8"], "i16"),
        _op("extsi", ["index"], "i64"),
        _op("cmpi", ["i8", "i8"], "i1", "predicate = -1 : i64"),
        _op("addi", ["i8", "i8"], "i16"),
        _op("addi", ["i8", "i16"], "i8"),
        _op("addi", ["i7", "i7"], "i7"),
    ],
)
def test_invalid_signatures(op):
    with pytest.raises(ValueError):
        expression(op, ["0"] * len(op.args))


def test_arity_and_unknown_type():
    with pytest.raises(ValueError):
        expression(_op("addi", ["i8", "i8"], "i8"), ["x"])
    with pytest.raises(ValueError):
        ctype("f32")


def test_nested_byte_expressions(tmp_path):
    result = execute(
        tmp_path,
        """
        func.func @mixed(%x: i8, %y: i8) -> i8 {
            %zero = arith.constant 0 : i8
            %step = arith.constant -7 : i8
            %m = arith.constant 15 : i8
            %q = arith.constant 3 : i8
            %bias = arith.addi %step, %x : i8
            %mask = arith.andi %bias, %m : i8
            %nonneg = arith.cmpi sge, %y, %zero : i8
            cf.cond_br %nonneg, ^positive, ^join
        ^positive:
            %lt = arith.cmpi ult, %x, %y : i8
            cf.cond_br %lt, ^other, ^join
        ^other:
            %bits = arith.shrui %x, %q : i8
            %or = arith.ori %bits, %mask : i8
            return %or : i8
        ^join:
            %p = arith.subi %y, %q : i8
            %r = arith.subi %x, %p : i8
            return %r : i8
        }
        func.func @outside(%x: i8, %y: i8) -> i1 {
            %m = arith.constant 15 : i8
            %lo = arith.cmpi ult, %x, %y : i8
            %hi = arith.cmpi ugt, %x, %m : i8
            %test = arith.ori %lo, %hi : i1
            %zero = arith.constant 0 : i8
            %selected = arith.select %test, %m, %zero : i8
            %nonzero = arith.cmpi ne, %selected, %zero : i8
            cf.cond_br %nonzero, ^yes, ^no
        ^yes:
            %one = arith.constant true
            return %one : i1
        ^no:
            %none = arith.constant false
            return %none : i1
        }
        """,
        """
        int main(void) {
            for (unsigned x = 0; x < 256; ++x)
                for (unsigned y = 0; y < 256; ++y) {
                    uint8_t expected = y < 128 && x < y
                        ? (x >> 3) | ((x + 249) & 15) : x - y + 3;
                    assert(mixed(x, y) == expected);
                    assert(outside(x, y) == (x < y || x > 15));
                }
        }
        """,
    )
    assert " & 0x80u)" in result.source and "!((" not in result.source
    assert " - 7u) & 0x0fu" in result.source


@pytest.mark.parametrize("bits", [8, 16])
def test_guarded_shift(tmp_path, bits):
    execute(
        tmp_path,
        f"""
    func.func @shift(%x:i{bits}, %n:i{bits}) -> i{bits} {{
        %width = arith.constant {bits} : i{bits}
        %zero = arith.constant 0 : i{bits}
        %ok = arith.cmpi ult, %n, %width : i{bits}
        %v = arith.shrui %x, %n : i{bits}
        %result = arith.select %ok, %v, %zero : i{bits}
        return %result : i{bits}
    }}
    """,
        f"""
    int main(void) {{
        for (unsigned i=0; i<=32; i++)
            assert(shift(UINT{bits}_MAX, i) == (i < {bits} ? UINT{bits}_MAX >> i : 0));
    }}
    """,
    )


def test_unsigned_endpoint_comparisons(tmp_path):
    result = execute(
        tmp_path,
        """
        func.func private @observe(i8) -> i8
        func.func @bounds(%arg: i8) -> i1 {
            %x = func.call @observe(%arg) : (i8) -> i8
            %zero = arith.constant 0 : i8
            %max = arith.constant -1 : i8
            %a = arith.cmpi ult, %x, %zero : i8
            %b = arith.cmpi uge, %x, %zero : i8
            %c = arith.cmpi ugt, %zero, %x : i8
            %d = arith.cmpi ule, %zero, %x : i8
            %e = arith.cmpi ugt, %x, %max : i8
            %f = arith.cmpi uge, %max, %x : i8
            %g = arith.ori %a, %c : i1
            %h = arith.ori %g, %e : i1
            %i = arith.andi %b, %d : i1
            %j = arith.andi %i, %f : i1
            %k = arith.cmpi ult, %h, %j : i1
            return %k : i1
        }
        func.func @negative(%x: i8) -> i1 {
            %zero = arith.constant 0 : i8
            %a = arith.cmpi slt, %x, %zero : i8
            return %a : i1
        }
        """,
        """
        static unsigned calls;
        uint8_t observe(uint8_t value) { ++calls; return value; }
        int main(void) {
            for (unsigned i = 0; i < 256; ++i) {
                assert(bounds(i));
                assert(negative(i) == (i >= 128));
            }
            assert(calls == 256);
            return 0;
        }
        """,
    )
    assert "observe(" in result.source and " < 0u" not in result.source


def test_zero_extension_bounds(tmp_path):
    result = execute(
        tmp_path,
        """
        func.func private @observe(i8) -> i8
        func.func @bounds(%arg: i8) -> i1 {
            %x = func.call @observe(%arg) : (i8) -> i8
            %wide = arith.extui %x : i8 to i16
            %wider = arith.extui %wide : i16 to i32
            %limit = arith.constant 255 : i16
            %past = arith.constant 256 : i32
            %negative = arith.constant -2 : i16
            %a = arith.cmpi ugt, %wide, %limit : i16
            %b = arith.cmpi ule, %past, %wider : i32
            %c = arith.cmpi uge, %wide, %negative : i16
            %d = arith.cmpi ult, %wide, %limit : i16
            %e = arith.ori %a, %b : i1
            %f = arith.ori %c, %d : i1
            %g = arith.ori %e, %f : i1
            return %g : i1
        }
        """,
        """
        static unsigned calls;
        uint8_t observe(uint8_t value) { ++calls; return value; }
        int main(void) {
            for (unsigned i = 0; i < 256; ++i)
                assert(bounds(i) == (i < 255));
            assert(calls == 256);
            return 0;
        }
        """,
    )
    assert " > 255u" not in result.source
