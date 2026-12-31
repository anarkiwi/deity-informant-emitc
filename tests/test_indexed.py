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


def test_named_helper_parameters_and_callers(tmp_path):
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
        semantics=Semantics(
            indexed=INDEXED, parameters={"send": ("channel", "value")}, sinks={("send", 1): "pitch"}
        ),
    )
    assert "static void send(uint8_t channel, uint16_t value)" in result.source
    assert "put(FIELD(channel), value);" in result.source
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
