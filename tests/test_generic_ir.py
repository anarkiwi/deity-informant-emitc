"""Import stock MLIR assembly and interrogate its verified generic form."""

import pytest

from deity_informant_emitc import ir


def ops(text):
    return ir.parse(text).regions[0][0].ops


def test_declarations_and_locations():
    decl, fn = ops("""
        func.func private @pair(i32 {llvm.zeroext}) -> (i32, i1)
        func.func @entry() -> i32 {
          %c = arith.constant -2 : i32
          %a, %b = func.call @pair(%c) : (i32) -> (i32, i1)
          return %a : i32 loc(callsite("odd) loc(," at "src":2:3))
        } loc("entry")
        """)
    assert decl.regions == [[]]
    assert decl.prop("function_type") == "(i32) -> (i32, i1)"
    assert fn.prop("sym_name") == "entry"
    assert decl.prop("arg_attrs") == "[{llvm.zeroext}]"
    assert fn.where == '"entry"'
    (block,) = fn.regions[0]
    c, call, ret = block.ops
    assert c.int_prop("value") == -2
    assert call.types == (["i32"], ["i32", "i1"])
    assert call.parent is block
    assert call.prop("callee") == "@pair"
    assert call.args == c.res
    assert ret.where == 'callsite("odd) loc(," at "src":2:3)'
    assert ret.args == call.res[:1]
    assert ret.args[0].endswith("#0")
    assert not ret.edges()


def test_elements():
    splat, arr, flag = ops("""
        memref.global "private" constant @s : memref<3x2xi8> = dense<255>
        memref.global "private" @v : memref<2x2xi16> = dense<[[42,1],[0,9]]>
        memref.global "private" @p : memref<2xi1> = dense<[false,true]>
        """)
    assert splat.ints("initial_value") == [-1] * 6
    assert splat.prop("constant") == ""
    assert arr.ints("initial_value") == [42, 1, 0, 9]
    assert flag.ints("initial_value") == [0, 1]
    with pytest.raises(ValueError):
        flag.ints("type")


def test_branch_positions():
    (fn,) = ops("""
        func.func @dispatch(%n: i8, %x: i32, %b: i1) {
          cf.switch %n : i8, [default: ^a(%x : i32), 255: ^b, 2: ^a(%x : i32)]
        ^a(%y: i32):
          cf.cond_br %b, ^c(%y : i32), ^b
        ^b:
          cf.br ^c(%x : i32)
        ^c(%z: i32):
          cf.switch %z : i32, [default: ^exit]
        ^exit:
          return
        }
        """)
    entry, a, b, c, exit_block = fn.regions[0]
    switch = entry.ops[0]
    assert entry.args[0] == (switch.args[0], "i8")
    assert switch.edges() == [(a.name, [1], None), (b.name, [], -1), (a.name, [2], 2)]
    assert a.ops[0].edges() == [(c.name, [1], True), (b.name, [], False)]
    assert b.ops[0].edges() == [(c.name, [0], None)]
    assert c.ops[0].edges() == [(exit_block.name, [], None)]


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "module {} garbage",
        "func.func private @f(i32 {llvm.signext})",
        "func.func @f() attributes {some.unknown} {return}",
        "func.func @f(%x:i8) {%y = arith.addi %x, %x overflow<nsw> : i8 return}",
        "func.func @bad() {return %x : i8}",
        "module { module {} }",
        "func.func @f(%c: i1) { scf.if %c { scf.yield } return }",
    ],
)
def test_rejected(bad):
    with pytest.raises(ValueError):
        ir.parse(bad)


def test_unconsumed(monkeypatch):
    def extra(*args, **_kwargs):
        return ir.subprocess.CompletedProcess(
            args, 0, stdout='"builtin.module"() ({\n^bb0:\n}) : () -> () loc(unknown)\nextra\n'
        )

    monkeypatch.setattr(ir.subprocess, "run", extra)
    with pytest.raises(ValueError, match="multiple top-level operations"):
        ir.parse("module {}")
