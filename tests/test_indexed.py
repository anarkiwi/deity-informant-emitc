"""Execute named address constructors, typed call operands and independent snapshots."""

import pytest
from test_generic_execution import execute

from deity_informant_emitc import Options, Semantics, emit

DECL = "func.func private @address(i8) -> i16\n"
INDEXED = {"address": ("FIELD", 0x1234, 3, "slot")}
WRITE = DECL + """
func.func private @put(i16,i8)
func.func @write(%i:i8,%v:i8) {
    %addr = func.call @address(%i):(i8)->i16 loc("address")
    func.call @put(%addr,%v):(i16,i8)->() loc("first")
    func.call @put(%addr,%v):(i16,i8)->() loc("second")
    return
}
"""


def test_indexed_parameter_and_direct_sink(tmp_path):
    result = execute(
        tmp_path,
        WRITE,
        """
        unsigned calls, n;
        void put(uint16_t a, uint8_t v) {
            ++calls;
            assert(a==0x1234u + n*3u && v==255-n);
        }
        int main(void) {
            for (n=0;n<256;n++) write(n,255-n);
            assert(calls==512);
        }
        """,
        semantics=Semantics(indexed=INDEXED, sinks={("put", 1, "address"): "level"}),
    )
    assert "address(" not in result.source + result.header
    assert "#define FIELD(index) (0x1234u + (index) * 3u)" in result.source
    assert result.source.endswith("#undef FIELD\n")
    assert "void write(uint8_t slot, uint8_t level)" in result.source
    assert result.source.count("put(FIELD(slot), level);") == 2
    origins = [locs for locs in result.source_map.values() if '"address"' in locs]
    assert len(origins) == 2 and '"first"' in origins[0] and '"second"' in origins[1]


@pytest.mark.parametrize("inline", [False, True])
def test_materialize_wrapping_selector_once(tmp_path, inline):
    source = WRITE.replace(
        "func.func @write(%i:i8,",
        """func.func private @get() -> i8
func.func @write(""",
    ).replace(
        "    %addr =",
        """    %x = func.call @get():()->i8
    %one = arith.constant 1:i8
    %i = arith.addi %x,%one:i8
    %addr =""",
    )
    result = execute(
        tmp_path,
        source,
        """
        unsigned gets_count, calls;
        uint8_t get(void) { return gets_count++; }
        void put(uint16_t a,uint8_t v) {
            assert(gets_count==v+1u && a==0x1234u+(uint8_t)(v+1)*3u);
            ++calls;
        }
        int main(void) {
            for(unsigned n=0;n<256;n++) write(n);
            assert(calls==512 && gets_count==256);
        }
        """,
        Options(inline=inline),
        semantics=Semantics(indexed=INDEXED),
    )
    assert result.source.count("get()") == 1
    assert "uint8_t slot =" in result.source
    assert result.source.count("FIELD(slot)") == (2 if inline else 1)


def test_induction_selector(tmp_path):
    result = execute(
        tmp_path,
        DECL + """
        func.func private @visit(i16)
        func.func @run() {
            %start = arith.constant 4:i8
            %zero = arith.constant 0:i8
            %delta = arith.constant -1:i8
            cf.br ^count(%start:i8)
        ^count(%i:i8):
            %target = func.call @address(%i):(i8)->i16
            func.call @visit(%target):(i16)->()
            %next = arith.addi %i,%delta:i8
            %done = arith.cmpi eq,%i,%zero:i8
            cf.cond_br %done, ^exit, ^count(%next:i8)
        ^exit:
            return
        }
        """,
        """
        unsigned n=5;
        void visit(uint16_t a) {assert(n && a==0x1234u+3u*--n);}
        int main(void) { run(); assert(!n); }
        """,
        semantics=Semantics(indexed=INDEXED),
    )
    assert "for (uint8_t slot = 5u; slot-- > 0u;)" in result.source
    assert "visit(FIELD(slot));" in result.source


@pytest.mark.parametrize("inline", [False, True])
def test_named_helper_parameters_and_callers(tmp_path, inline):
    result = execute(
        tmp_path,
        DECL + """
        func.func private @put(i16,i16)
        func.func private @send(%i:i8,%word:i16) {
            %target = func.call @address(%i):(i8)->i16
            func.call @put(%target,%word):(i16,i16)->()
            return
        }
        func.func @run(%n:i8,%x:i16) {
            %one = arith.constant 1:i16
            %sum = arith.addi %x,%one:i16
            func.call @send(%n,%sum):(i8,i16)->()
            return
        }
        """,
        """
        void put(uint16_t a,uint16_t x){ assert(a==0x123au && !x); }
        int main(void) { run(2,65535); }
        """,
        Options(inline=inline),
        semantics=Semantics(
            indexed=INDEXED, parameters={"send": ("channel", "value")}, sinks={("send", 1): "pitch"}
        ),
    )
    assert "static void send(uint8_t channel, uint16_t value)" in result.source
    if inline:
        assert "put(FIELD(channel), value);" in result.source
        assert "send(channel, mlir_arg1 + 1u);" in result.source
        assert "pitch" not in result.source
    else:
        assert "send(channel, pitch);" in result.source


def test_ambiguous_hints_and_collisions():
    source = WRITE.replace("func.func @write", "func.func private @slot()\nfunc.func @write")
    source = source.replace("    return", "    func.call @other(%v):(i8)->()\n    return")
    result = emit(
        "func.func private @other(i8)\n" + source,
        semantics=Semantics(indexed=INDEXED, sinks={("put", 1): "volume", ("other", 0): "mode"}),
    )
    assert "put(FIELD(slot_1), mlir_arg1)" in result.source
    assert "volume" not in result.source and "mode" not in result.source


@pytest.mark.parametrize(
    "spec",
    [
        ("break", 0, 1, "index"),
        ("write", 0, 1, "index"),
        ("INT_MAX", 0, 1, "index"),
        ("FIELD", 0, 1, "uint8_t"),
        ("FIELD", 0, 1, "mlir_v1"),
        ("FIELD", 0, 1, "i++"),
        ("FIELD", -1, 1, "index"),
        ("FIELD", 0, -1, "index"),
        ("FIELD", 1, 257, "index"),
        ("FIELD", True, 1, "index"),
    ],
)
def test_reject_invalid_spec(spec):
    with pytest.raises(ValueError):
        emit(WRITE, semantics=Semantics(indexed={"address": spec}))


@pytest.mark.parametrize(
    "source",
    [
        "func.func private @address(i16)->i16",
        "func.func private @address(i8)->i8",
        "func.func private @address(%i:i8)->i16 { %r=arith.extui %i:i8 to i16 return %r:i16 }",
        "memref.global @address : memref<1xi8>",
    ],
)
def test_require_private_constructor_declaration(source):
    with pytest.raises(ValueError, match="indexed declaration"):
        emit(source, semantics=Semantics(indexed=INDEXED))


def test_constant_at_address_limit_and_unused_call(tmp_path):
    execute(
        tmp_path,
        DECL + """
        func.func @top(%x:i8) -> i16 {
            %max = arith.constant -1:i8
            %one = arith.constant 1:i16
            %ignored = func.call @address(%x):(i8)->i16
            %last = func.call @address(%max):(i8)->i16
            %sum = arith.addi %last,%one:i16
            return %sum:i16
        }
        """,
        "int main(void) { assert(top(0)==0); }",
        semantics=Semantics(indexed={"address": ("LIMIT", 0, 257, "index")}),
    )


def test_independent_snapshot_names(tmp_path):
    result = execute(
        tmp_path,
        """
        memref.global @bytes : memref<2xi8> = dense<1>
        func.func private @change()
        func.func @sample() -> i8 {
            %ref = memref.get_global @bytes : memref<2xi8>
            %i = arith.constant 0:index
            %a = memref.load %ref[%i]:memref<2xi8>
            func.call @change():()->()
            %b = memref.load %ref[%i]:memref<2xi8>
            func.call @change():()->()
            %x = arith.subi %b,%a:i8
            return %x:i8
        }
        """,
        """
        void change(void) { ++mlir_state.rows[0].level; }
        int main(void) { assert(sample()==1 && mlir_state.rows[0].level==3); }
        """,
        Options(reuse_temporaries=False, group_state=True),
        semantics=Semantics(records={"bytes": ("rows", ("level", "mode"))}),
    )
    assert "uint8_t level =" in result.source and "uint8_t level_1 =" in result.source


@pytest.mark.parametrize(
    "layout",
    [
        Semantics(parameters={"write": ("x",)}),
        Semantics(parameters={"write": ("if", "y")}),
        Semantics(sinks={("put", -1): "word"}),
        Semantics(sinks={("put", 1): "int"}),
    ],
)
def test_invalid_names(layout):
    with pytest.raises(ValueError):
        emit(WRITE, semantics=layout)


def test_inline_paired_table_operands(tmp_path):
    result = execute(
        tmp_path,
        """
        memref.global constant @lower : memref<4xi8> = dense<[1,2,3,4]>
        memref.global constant @upper : memref<4xi8> = dense<[9,8,7,6]>
        func.func private @send(i16)
        func.func private @pack(%l:i8,%h:i8)->i16 {
            %bits = arith.constant 8:i16
            %lo = arith.extui %l:i8 to i16
            %hi = arith.extui %h:i8 to i16
            %msb = arith.shli %hi,%bits:i16
            %word = arith.ori %lo,%msb:i16
            return %word:i16
        }
        func.func @table(%offset:i8) {
            %lo = memref.get_global @lower:memref<4xi8>
            %hi = memref.get_global @upper:memref<4xi8>
            %i = arith.index_castui %offset:i8 to index
            %l = memref.load %lo[%i]:memref<4xi8>
            %h = memref.load %hi[%i]:memref<4xi8>
            %value = func.call @pack(%l,%h):(i8,i8)->i16
            func.call @send(%value):(i16)->()
            return
        }
        """,
        """
        unsigned n;
        void send(uint16_t x) { assert(x==256*(9-n)+1+n); }
        int main(void) { for(n=0;n<4;n++) table(n); }
        """,
        Options(reuse_temporaries=False),
        semantics=Semantics(
            parameters={"table": ("index",), "pack": ("low", "high")}, sinks={("send", 0): "pitch"}
        ),
    )
    assert "send(pack(lower[index], upper[index]));" in result.source


@pytest.mark.parametrize("reuse", [True, False])
def test_snapshot_beats_parameter_hint(tmp_path, reuse):
    result = execute(
        tmp_path,
        """
        memref.global @bytes : memref<2xi8> = dense<7>
        memref.global @status : memref<2xi8> = dense<13>
        func.func private @change()
        func.func private @pair(i8,i8)
        func.func @sample() {
            %ref = memref.get_global @bytes : memref<2xi8>
            %flags = memref.get_global @status : memref<2xi8>
            %i = arith.constant 0:index
            %x = memref.load %ref[%i]:memref<2xi8>
            %y = memref.load %flags[%i]:memref<2xi8>
            func.call @change():()->()
            func.call @pair(%x,%y):(i8,i8)->()
            return
        }
        """,
        """
        void change(void) { ++mlir_state.rows[0].level; ++mlir_state.status[0]; }
        void pair(uint8_t x,uint8_t y) { assert(x==7 && y==13); }
        int main(void) { sample(); }
        """,
        Options(reuse_temporaries=reuse, group_state=True),
        semantics=Semantics(
            records={"bytes": ("rows", ("level", "mode"))},
            views={("status", 0): "flags"},
            parameters={"pair": ("low", "high")},
        ),
    )
    assert "pair(level, flags_1);" in result.source


JOIN = """
func.func private @send(i16)
func.func @select_word(%x:i16,%b:i1) {
    %m1=arith.constant 255:i16
    %m2=arith.constant -256:i16
    %low=arith.andi %x,%m1:i16
    %high=arith.andi %x,%m2:i16
    cf.cond_br %b,^left,^right
^left:
    cf.br ^merge(%low:i16)
^right:
    cf.br ^merge(%high:i16)
^merge(%word:i16):
    func.call @send(%word):(i16)->()
    return
}
"""


@pytest.mark.parametrize("inline", [True, False])
def test_role_through_masked_join(tmp_path, inline):
    options = Options(inline=inline)
    result = execute(
        tmp_path,
        JOIN,
        """
        static unsigned expected;
        void send(uint16_t x) { assert(x==expected); }
        int main(void) {
            for (unsigned x=0;x<65536;x++) {
                expected=x & 255u; select_word(x,true);
                expected=x & 65280u; select_word(x,false);
            }
        }
        """,
        options,
        semantics=Semantics(sinks={("send", 0): "pitch"}),
    )
    assert "uint16_t mlir_arg0, bool mlir_arg1" in result.source
    assert "send(pitch" in result.source
    assert result.source.count(" = ") == emit(JOIN, options=options).source.count(" = ")
    if not inline:
        assert "pitch = mlir_arg0 & 0xffu;" in result.source
        assert "pitch_1 = mlir_arg0 & 0xff00u;" in result.source


def test_loop_role_and_conflicting_destinations():
    source = """
    func.func private @send(i16)
    func.func private @store(i16)
    func.func @run(%seed:i16,%n:i8) {
        %one=arith.constant 1:i8
        %zero=arith.constant 0:i8
        cf.br ^loop(%seed,%n:i16,i8)
    ^loop(%v:i16,%count:i8):
        %next=arith.subi %count,%one:i8
        %done=arith.cmpi eq,%next,%zero:i8
        cf.cond_br %done,^exit(%v:i16),^loop(%v,%next:i16,i8)
    ^exit(%out:i16):
        func.call @send(%out):(i16)->()
        func.call @store(%v):(i16)->()
        return
    }
    """
    for name in ("pitch", "position"):
        result = emit(
            source,
            options=Options(inline=False),
            semantics=Semantics(sinks={("send", 0): "pitch", ("store", 0): name}),
        )
        assert ("void run(uint16_t pitch," in result.source) == (name == "pitch")
        assert ("void run(uint16_t mlir_arg0," in result.source) == (name == "position")


def test_role_stops_at_widening():
    result = emit(
        """
        func.func private @send(i16)
        func.func @run(%seed:i8) {
            %x = arith.extui %seed:i8 to i16
            func.call @send(%x):(i16)->()
            return
        }
        """,
        semantics=Semantics(sinks={("send", 0): "pitch"}),
    )
    assert "send(mlir_arg0);" in result.source
    assert "pitch" not in result.source
