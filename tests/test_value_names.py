"""Location-based roles for surviving C locals and typed updates."""

import pytest
from test_generic_execution import execute

from deity_informant_emitc import Options, Semantics, emit

READ = """
func.func private @read_byte() -> i8
func.func private @observe(i8)
func.func @run(%x:i8) -> i8 {
    %a = func.call @read_byte():()->i8 loc("site:1"("old"))
    %b = func.call @read_byte():()->i8 loc("site:2")
    func.call @observe(%b):(i8)->()
    %r = arith.addi %a,%x:i8 loc("sum")
    return %r:i8
}
"""


def test_exact_tags_strong_names_and_inline_expressions(tmp_path):
    result = execute(
        tmp_path,
        READ,
        """
        unsigned n;
        uint8_t read_byte(void) { return ++n; }
        void observe(uint8_t x) { assert(x==2); }
        int main(void) { assert(run(255)==0 && n==2); }
        """,
        semantics=Semantics(
            sinks={("observe", 0): "sample"},
            values={"site:1": "sample", "site:2": "other", "sum": "total"},
        ),
    )
    assert "uint8_t sample_1 = read_byte();" in result.source
    assert "observe(sample);" in result.source
    assert "other" not in result.source and "total" not in result.source
    assert any('"site:1"("old")' in locs for locs in result.source_map.values())
    assert "uint8_t mlir_arg0" in result.source


@pytest.mark.parametrize("location", ['"site:10"', '"outer"("site:1")', '"site:1":1:1'])
def test_only_outer_named_location(location):
    program = READ.replace('"site:1"("old")', location)
    plain = emit(program)
    result = emit(program, semantics=Semantics(values={"site:1": "sample"}))
    assert result == plain


@pytest.mark.parametrize("second", ["earlier", "later", None])
def test_reused_storage_requires_matching_roles(second):
    program = READ.replace("    %b =", "    func.call @observe(%a):(i8)->()\n    %b =").replace(
        "arith.addi %a,%x", "arith.addi %b,%x"
    )
    tags = {"site:1": "earlier"}
    if second:
        tags["site:2"] = second
    result = emit(program, semantics=Semantics(values=tags))
    assert result.source.count("earlier = read_byte();") == (2 if second == "earlier" else 0)
    assert "later" not in result.source
    assert result.source.count("= read_byte();") == 2


def test_conflicting_sinks_block_fallback():
    program = "func.func private @send(i8)\n" + READ.replace(
        "    %r =", "    func.call @send(%b):(i8)->()\n    %r ="
    )
    result = emit(
        program,
        semantics=Semantics(
            sinks={("observe", 0): "first", ("send", 0): "second"}, values={"site:2": "fallback"}
        ),
    )
    assert "fallback" not in result.source
    assert "observe(mlir_v" in result.source


def test_outlined_results_and_captured_parameters(tmp_path):
    result = execute(
        tmp_path,
        """
        func.func private @inc(i8)->i8
        func.func @nested(%a:i1,%b:i1,%c:i1,%x:i8) -> i8 {
          %y = func.call @inc(%x):(i8)->i8 loc("outside")
          cf.cond_br %a, ^arm, ^outside
        ^outside:
          return %y:i8
        ^arm:
          %v = func.call @inc(%y):(i8)->i8 loc("inside")
          cf.cond_br %b, ^inner, ^skip
        ^inner:
          cf.cond_br %c, ^more, ^less
        ^more:
          return %v:i8
        ^less:
          return %y:i8
        ^skip:
          return %x:i8
        }
        """,
        """
        uint8_t inc(uint8_t x) { return x+1; }
        int main(void) {
            for(unsigned i=0;i<8;++i) for(unsigned x=0;x<256;++x) {
                int a=i&1, b=i&2, c=i&4;
                assert(nested(a,b,c,x)==(uint8_t)(x+(!a ? 1 : !b ? 0 : c ? 2 : 1)));
            }
        }
        """,
        Options(reuse_temporaries=False),
        semantics=Semantics(values={"outside": "seed", "inside": "incremented"}),
    )
    assert result.pieces["nested"]
    assert "incremented = inc(" in result.source
    assert "seed = inc(" in result.source
    assert result.source.count("uint8_t seed") == 1


@pytest.mark.parametrize("record", [True, False])
@pytest.mark.parametrize("explicit", [True, False])
def test_update_name_priority(tmp_path, record, explicit):
    result = execute(
        tmp_path,
        """
        memref.global @state : memref<2xi8> = dense<0>
        func.func private @observe(i8)
        func.func @step() -> i8 {
            %state = memref.get_global @state : memref<2xi8>
            %i = arith.constant 0:index
            %one = arith.constant 1:i8
            %x = memref.load %state[%i]:memref<2xi8>
            %next = arith.subi %x,%one:i8 loc("change")
            memref.store %next,%state[%i]:memref<2xi8>
            func.call @observe(%next):(i8)->()
            return %next:i8
        }
        """,
        """
        unsigned n;
        void observe(uint8_t v) { assert(v==(uint8_t)--n); }
        int main(void) {
            for (unsigned i=0;i<256;++i) {
                uint8_t x=step();
                assert(x==(uint8_t)(255-i));
            }
        }
        """,
        Options(group_state=True),
        semantics=Semantics(
            records={"state": ("rows", ("ticks", "mode"))} if record else {},
            views={} if record else {("state", 0): "timer"},
            sinks={("observe", 0): "observed"} if explicit else {},
            values={"change": "fallback"},
        ),
    )
    target = "next_ticks" if record else "next_timer"
    assert f"uint8_t {'observed' if explicit else target} = --" in result.source
    assert "fallback" not in result.source


@pytest.mark.parametrize(
    "tag,hint", [("", "correct"), ("site", "if"), ("site", "mlir_v0"), ("site", "x+y")]
)
def test_validate_value_hints(tag, hint):
    with pytest.raises(ValueError):
        emit(READ, semantics=Semantics(values={tag: hint}))


@pytest.mark.parametrize("reuse", [True, False])
def test_proven_record_selector(tmp_path, reuse):
    result = execute(
        tmp_path,
        """
        memref.global @rows : memref<256xi8> = dense<0>
        func.func private @choose(i8)->i8
        func.func @set(%i:i8,%x:i8) {
            %ref = memref.get_global @rows:memref<256xi8>
            %one = arith.constant 1:i8
            %value = func.call @choose(%i):(i8)->i8 loc("choice")
            %addr = arith.shli %value,%one:i8
            %idx = arith.index_castui %addr:i8 to index
            memref.store %x,%ref[%idx]:memref<256xi8>
            return
        }
        """,
        """
        uint8_t choose(uint8_t x) { return x+1; }
        int main(void) {
            for (int i=0;i<256;i++) {
                set(i,i);
                assert(mlir_state.rows[(i+1)%128].level==i);
            }
        }
        """,
        Options(group_state=True, reuse_temporaries=reuse),
        semantics=Semantics(
            records={"rows": ("rows", ("level", "mode"))}, values={"choice": "generic"}
        ),
    )
    row = "record_index" if reuse else "record_index_1"
    assert "record_index = choose(mlir_arg0);" in result.source
    assert f"{row} = record_index & 0x7fu;" in result.source
    assert f"rows[{row}].level" in result.source
