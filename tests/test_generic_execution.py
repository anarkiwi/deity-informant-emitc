"""Behavioral contracts for the standalone MLIR-to-C99 path."""

import subprocess

import pytest

from deity_informant_emitc import emit, Options


def execute(folder, program, driver, options=Options()):
    result = emit(program, options=options)
    (folder / "generated.h").write_text(result.header)
    (folder / "generated.c").write_text(result.source)
    (folder / "driver.c").write_text('#include "generated.h"\n#include <assert.h>\n' + driver)
    subprocess.run(
        [
            "gcc",
            "-std=c99",
            "-pedantic-errors",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=undefined",
            "-fno-sanitize-recover",
            "-O2",
            "driver.c",
            "generated.c",
            "-o",
            "run",
        ],
        cwd=folder,
        check=True,
        timeout=20,
    )
    subprocess.run([str(folder / "run")], cwd=folder, check=True, timeout=5)
    return result


LOOP = """
func.func @swap(%x:i32,%y:i32,%count:i8) -> (i32,i32) {
  %one = arith.constant 1 : i8
  %zero = arith.constant 0 : i8
  cf.br ^loop(%x,%y,%count : i32,i32,i8)
^loop(%a:i32,%b:i32,%n:i8):
  %next = arith.subi %n,%one : i8 loc("decrement")
  %more = arith.cmpi ne,%next,%zero : i8
  cf.cond_br %more, ^loop(%b,%a,%next : i32,i32,i8), ^done
^done:
  return %b,%a : i32,i32
}
func.func @pair(%x:i32,%y:i32,%count:i8) -> i64 {
  %lo,%hi=func.call @swap(%x,%y,%count) : (i32,i32,i8) -> (i32,i32)
  %l = arith.extui %lo : i32 to i64
  %h = arith.extui %hi : i32 to i64
  %bits = arith.constant 32 : i64
  %high = arith.shli %h,%bits : i64
  %result = arith.ori %l,%high : i64
  return %result : i64
}
"""


@pytest.mark.parametrize("structured", [True, False])
@pytest.mark.parametrize("inline", [True, False])
def test_parallel_backedge(tmp_path, structured, inline):
    result = execute(
        tmp_path,
        LOOP,
        """
    int main(void) {
        for (unsigned i=1; i<=255; ++i) {
            uint64_t expected = i%2 ? 0x12345678abcdef01ull : 0xabcdef0112345678ull;
            assert(pair(0x12345678,0xabcdef01,i)==expected);
        }
    }
    """,
        Options(structured=structured, inline=inline),
    )
    assert ("for (;;)" in result.source) == structured
    assert result.source.count("= swap(") == 1
    lines = result.source.splitlines()
    marks = [lines[n - 1] for n, locs in result.source_map.items() if '"decrement"' in locs]
    assert any("-" in line for line in marks)
    assert not result.diagnostics


def test_port_and_memory(tmp_path):
    result = execute(
        tmp_path,
        """
    memref.global @words : memref<2x2xi16> = dense<[[1,2],[3,65535]]>
    memref.global "private" constant @bases : memref<2xi32> = dense<42>
    func.func private @output(i32,i8)
    func.func @transfer(%j:i32) -> i16 {
      %words = memref.get_global @words : memref<2x2xi16>
      %bases = memref.get_global @bases : memref<2xi32>
      %i=arith.index_castui %j : i32 to index
      %k=arith.constant 1 : index
      %x=memref.load %words[%k,%i] : memref<2x2xi16>
      %p=memref.load %bases[%i] : memref<2xi32>
      %low=arith.trunci %x : i16 to i8
      %shift=arith.constant 8 : i16
      %high=arith.shrui %x,%shift : i16
      %h=arith.trunci %high : i16 to i8
      func.call @output(%p,%h) : (i32,i8)->()
      func.call @output(%p,%low) : (i32,i8)->()
      memref.store %high,%words[%k,%i] : memref<2x2xi16>
      return %x : i16
    }
    """,
        """
    static unsigned n;
    static uint8_t bytes[2];
    void output(uint32_t p,uint8_t v){assert(p==42);bytes[n++]=v;words[1][1]=0;}
    int main(void){
      assert(words[1][1]==65535);
      words[1][1]=0x81a5;
      assert(transfer(1)==0x81a5 && words[1][1]==0x81);
      assert(n==2 && bytes[0]==0x81 && bytes[1]==0xa5);
    }
    """,
    )
    assert "bases" not in result.header


def test_switch_and_shared_join(tmp_path):
    execute(
        tmp_path,
        """
    func.func @route(%x:i8) -> i8 {
      %one=arith.constant 1 : i8
      %two=arith.constant 2 : i8
      cf.switch %x : i8, [
        default: ^other,
        255: ^join(%one : i8),
        2: ^join(%two : i8)
      ]
    ^other:
      %n = arith.addi %x,%one : i8
      cf.br ^join(%n : i8)
    ^join(%v:i8):
      return %v : i8
    }
    """,
        "int main(void){assert(route(255)==1 && route(2)==2 && route(3)==4);}",
    )


def test_entry_join_and_recursive_call(tmp_path):
    execute(
        tmp_path,
        """
    func.func @count(%n:i16) -> i16 {
      %zero=arith.constant 0 : i16
      %one=arith.constant 1 : i16
      %end=arith.cmpi eq,%n,%zero : i16
      cf.cond_br %end, ^done(%one : i16), ^again
    ^again:
      %dec=arith.subi %n,%one : i16
      %v=func.call @count(%dec) : (i16)->i16
      %sum=arith.addi %v,%v : i16
      cf.br ^done(%sum : i16)
    ^done(%r:i16):
      return %r : i16
    }
    """,
        "int main(void){assert(count(10)==1024);}",
    )


def test_partial_values(tmp_path):
    result = execute(
        tmp_path,
        """
    func.func @choose(%a:i1) -> i8 {
      %p=ub.poison : i8
      %k=arith.constant 34 : i8
      %v=arith.select %a,%k,%p : i8
      return %v : i8
    }
    """,
        "int main(void){assert(choose(true)==34);}",
    )
    assert "poison" in result.diagnostics[0]


@pytest.mark.parametrize(
    "source",
    [
        "func.func @while() {return}",
        "func.func @unsupported(%x:f32) {return}",
        "memref.global @data : memref<2xf64> = dense<0.0>",
        'func.func @effect(%a:i1) {cf.assert %a, "unexpected" return}',
    ],
)
def test_diagnostics(source):
    with pytest.raises(ValueError):
        emit(source)


def test_external_array_preserves_stride_and_leaves_outer_bound_to_owner(tmp_path):
    text = """
    memref.global constant @values : memref<2x3xi16>
    func.func @lookup(%i:index) -> i16 {
        %a = memref.get_global @values : memref<2x3xi16>
        %k = arith.constant 2 : index
        %v = memref.load %a[%i,%k] : memref<2x3xi16>
        return %v : i16
    }
    """
    result = execute(
        tmp_path,
        text,
        """
    const uint16_t values[2][3] = {{0,1,2},{3,4,5}};
    int main(void) { assert(lookup(1) == 5); }
    """,
    )
    assert "extern const uint16_t values[][3];" in result.source
    assert emit(text.replace("2x3", "7x3")).source == result.source


def test_dense_index_splat(tmp_path):
    execute(
        tmp_path,
        """
    memref.global constant @bases : memref<2x3xindex> = dense<17>
    func.func @offset(%i:index) -> index {
        %ref = memref.get_global @bases : memref<2x3xindex>
        %two = arith.constant 2 : index
        %v = memref.load %ref[%i,%two] : memref<2x3xindex>
        return %v : index
    }
    """,
        "int main(void) { assert(offset(1) == 17); }",
    )
