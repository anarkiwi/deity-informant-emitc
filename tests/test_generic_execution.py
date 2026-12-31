"""Behavioral contracts for the standalone MLIR-to-C99 path."""

import subprocess

import pytest

from deity_informant_emitc import emit, Options


def execute(folder, program, driver, options=Options(), *, semantics=None):
    result = emit(program, options=options, semantics=semantics)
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


def test_scalar_storage_across_units(tmp_path):
    options = Options(scalarize=True)
    access = """
    memref.global @cell : memref<1xi8>
    func.func @take(%value:i8) -> i8 {
      %cell = memref.get_global @cell : memref<1xi8>
      %zero = arith.constant 0 : index
      %old = memref.load %cell[%zero] : memref<1xi8>
      memref.store %value, %cell[%zero] : memref<1xi8>
      return %old : i8
    }
    """
    definition = "memref.global @cell : memref<1xi8> = dense<37>"
    assert "cell[1]" in emit(definition).source
    driver = emit(definition, options=options).source
    result = execute(
        tmp_path,
        access,
        driver + """
        int main(void) {
            assert(take(91) == 37);
            assert(cell == 91);
        }
        """,
        options,
    )
    assert "extern uint8_t cell;" in result.header
    assert "cell[" not in result.source


DESCENDING = """
func.func private @visit(i8)
func.func @walk() {
  %start = arith.constant 15 : i8
  %step = arith.constant -7 : i8
  %limit = arith.constant 7 : i8
  cf.br ^loop(%start : i8)
^loop(%counter:i8):
  func.call @visit(%counter) : (i8) -> ()
  %next = arith.addi %counter, %step : i8
  %stop = arith.cmpi ult,%counter,%limit : i8
  cf.cond_br %stop, ^done, ^loop(%next : i8)
^done:
  return
}
"""


@pytest.mark.parametrize("live", [False, True])
def test_counted_wrap(tmp_path, live):
    program = DESCENDING
    if live:
        program = program.replace("^done:\n", "^done:\n  func.call @visit(%counter) : (i8) -> ()\n")
    result = execute(
        tmp_path,
        program,
        """
    static unsigned n;
    void visit(uint8_t x) {
        static const unsigned expected[] = {15,8,1,1};
        assert(n < 4 && x == expected[n++]);
    }
    int main(void) { walk(); assert(n == COUNT); }
    """.replace("COUNT", str(4 if live else 3)),
    )
    assert ("for (uint8_t" in result.source) != live


def test_short_circuit_store(tmp_path):
    program = """
    memref.global @state : memref<1xi8> = dense<2>
    func.func @step(%enable:i1) -> i8 {
      %slot = memref.get_global @state : memref<1xi8>
      %index = arith.constant 0 : index
      %zero = arith.constant 0 : i8
      %one = arith.constant 1 : i8
      cf.cond_br %enable, ^update, ^done
    ^update:
      %x = memref.load %slot[%index] : memref<1xi8>
      %next = arith.subi %x,%one : i8
      memref.store %next,%slot[%index] : memref<1xi8>
      %test = arith.cmpi eq,%next,%zero : i8
      cf.cond_br %test, ^hit, ^done
    ^hit:
      return %one : i8
    ^done:
      return %zero : i8
    }
    """
    result = execute(
        tmp_path,
        program,
        """
    int main(void) {
       assert(!step(false) && state == 2);
       assert(!step(true) && state == 1);
       assert(step(true) && state == 0);
       assert(!step(true) && state == 255);
    }
    """,
        Options(scalarize=True),
    )
    assert "&&" in result.source


def test_snapshot_across_write_and_call(tmp_path):
    program = """
    memref.global @cell : memref<1xi8> = dense<12>
    func.func private @mutate()
    func.func @snapshot(%x:i8) -> i16 {
      %p = memref.get_global @cell : memref<1xi8>
      %i = arith.constant 0 : index
      %first = memref.load %p[%i] : memref<1xi8>
      memref.store %x,%p[%i] : memref<1xi8>
      %second = memref.load %p[%i] : memref<1xi8>
      func.call @mutate() : () -> ()
      %a = arith.extui %first : i8 to i16
      %b = arith.extui %second : i8 to i16
      %result = arith.muli %a,%b : i16
      return %result : i16
    }
    """
    execute(
        tmp_path,
        program,
        """
    void mutate(void) { cell = 55; }
    int main(void) {
        assert(snapshot(100) == 1200);
        assert(snapshot(255) == 14025);
    }
    """,
        Options(scalarize=True),
    )


def test_parameter_parallel_swap(tmp_path):
    program = """
    func.func @swap(%a:i8,%b:i8,%repeat:i1) -> i8 {
      %stop = arith.constant false
      cf.br ^loop(%a,%b,%repeat:i8,i8,i1)
    ^loop(%x:i8,%y:i8,%more:i1):
      cf.cond_br %more, ^loop(%y,%x,%stop:i8,i8,i1), ^end
    ^end:
      return %x : i8
    }
    """
    result = execute(
        tmp_path,
        program,
        """
    int main(void) {
        assert(swap(111,222,false) == 111);
        assert(swap(111,222,true) == 222);
    }
    """,
    )
    assert "mlir_arg0 = mlir_arg1;" in result.source


def test_pure_call_and_constant_edge(tmp_path):
    program = """
    memref.global @cell : memref<1xi8> = dense<9>
    func.func private @wide(%x:i8) -> i16 {
      %v = arith.extui %x : i8 to i16
      return %v : i16
    }
    func.func @step(%change:i1) -> i16 {
      %i = arith.constant 0 : index
      %p = memref.get_global @cell : memref<1xi8>
      %inc = arith.constant 7 : i8
      %old = memref.load %p[%i] : memref<1xi8>
      %prev = func.call @wide(%old) : (i8) -> i16
      cf.cond_br %change, ^init, ^end(%inc:i8)
    ^init:
      memref.store %inc,%p[%i] : memref<1xi8>
      cf.br ^end(%inc:i8)
    ^end(%n:i8):
      %delta = func.call @wide(%n) : (i8) -> i16
      %val = arith.addi %delta,%prev : i16
      return %val : i16
    }
    """
    result = execute(
        tmp_path,
        program,
        """
    int main(void) {
        assert(step(false) == 16 && cell == 9);
        assert(step(true) == 16 && cell == 7);
        assert(step(false) == 14);
    }
    """,
        Options(scalarize=True),
    )
    assert "wide(7u)" in result.source


def test_implicit_return_location():
    result = emit('module { func.func @finish() { return loc("exit") } }')
    assert result.source_map[len(result.source.splitlines())] == ('"exit"',)


def test_scalar_constant_wraps_in_narrow_destination(tmp_path):
    execute(
        tmp_path,
        """
        memref.global constant @mask : memref<1xi8> = dense<31>
        func.func @scale() -> i8 {
            %i = arith.constant 0 : index
            %g = memref.get_global @mask : memref<1xi8>
            %c = memref.load %g[%i] : memref<1xi8>
            %s = arith.constant 4 : i8
            %r = arith.shli %c, %s : i8
            return %r : i8
        }
        """,
        "int main(void) { assert(scale() == 240); }",
        Options(scalarize=True),
    )


def test_grouped_state_linkage(tmp_path):
    options = Options(group_state=True, scalarize=True)
    state = emit(
        """
        memref.global @pos : memref<1xi8> = dense<1>
        memref.global @data : memref<2xi8> = dense<[7, 8]>
    """,
        options=options,
    )
    code = emit(
        """
        memref.global @pos : memref<1xi8>
        memref.global @data : memref<2xi8>
        memref.global constant @delta : memref<1xi8> = dense<2>
        func.func @bump() {
            %p = memref.get_global @pos : memref<1xi8>
            %d = memref.get_global @data : memref<2xi8>
            %c = memref.get_global @delta : memref<1xi8>
            %z = arith.constant 0 : index
            %a = memref.load %p[%z] : memref<1xi8>
            %i = arith.index_castui %a : i8 to index
            %v = memref.load %d[%i] : memref<2xi8>
            %n = memref.load %c[%z] : memref<1xi8>
            %r = arith.addi %v, %n : i8
            memref.store %r, %d[%i] : memref<2xi8> loc("update")
            return
        }
    """,
        options=options,
    )
    assert "uint8_t data[2];" in code.source
    assert "extern const uint8_t delta;" in code.header
    assert any('"update"' in loc for loc in code.source_map.values())
    (tmp_path / "state.c").write_text(state.source)
    (tmp_path / "code.c").write_text(code.source)
    (tmp_path / "main.c").write_text(state.header + code.header + """
        int main(void) {
            bump();
            mlir_state.pos = 0;
            bump();
            return mlir_state.data[0] != 9 || mlir_state.data[1] != 10;
        }
    """)
    subprocess.run(
        [
            "gcc",
            "-std=c99",
            "-pedantic-errors",
            "-Wall",
            "-Werror",
            "main.c",
            "state.c",
            "code.c",
            "-o",
            "test",
        ],
        check=True,
        cwd=tmp_path,
    )
    subprocess.run(["./test"], cwd=tmp_path, check=True)


@pytest.mark.parametrize(
    "program",
    [
        "memref.global @mlir_state : memref<2xi8>",
        "memref.global @a : memref<1xi8> = dense<1>\nmemref.global @b : memref<1xi8>",
    ],
)
def test_invalid_grouped_linkage(program):
    with pytest.raises(ValueError, match="grouped state"):
        emit(program, options=Options(group_state=True))


def test_imported_data(tmp_path):
    external = """
        memref.global @pos : memref<1xi8>
        memref.global constant @input : memref<2xi8>
    """
    opts = Options(group_state=True, scalarize=True, imported_data=True)
    data = emit(
        """
        memref.global @pos : memref<1xi8> = dense<1>
        memref.global constant @input : memref<2xi8> = dense<[8, 9]>
        """,
        options=opts,
    )
    code = emit(
        external + """
        func.func @read() -> i8 {
            %a = func.call @load() : () -> i8
            return %a : i8
        }
        func.func private @load() -> i8 {
            %a = memref.get_global @pos : memref<1xi8>
            %b = memref.get_global @input : memref<2xi8>
            %z = arith.constant 0 : index
            %i = memref.load %a[%z] : memref<1xi8>
            %j = arith.index_castui %i : i8 to index
            %r = memref.load %b[%j] : memref<2xi8>
            return %r : i8
        }
        """,
        options=opts,
    )
    assert "extern " not in code.source
    assert "struct mlir_state" not in code.source
    assert "uint8_t read(void);" in code.header
    src = tmp_path / "one.c"
    src.write_text(data.source + code.source + "int main(void) { return read() != 9; }")
    subprocess.run(["gcc", "-std=c99", "-Werror", str(src), "-o", "one"], cwd=tmp_path, check=True)
    subprocess.run(["./one"], cwd=tmp_path, check=True, timeout=5)
