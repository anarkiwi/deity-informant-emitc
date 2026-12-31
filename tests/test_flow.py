"""Evidence-based names across MLIR call and control-flow boundaries."""

import pytest

from test_generic_execution import execute
from deity_informant_emitc import Flow, Options, Semantics, emit


def test_output_across_calls_and_loop(tmp_path):
    source = """
    func.func private @put(i16,i8)
    func.func private @copy(%a:i8) -> i8 {
      return %a:i8
    }
    func.func private @relay(%a:i8) {
      %address = arith.constant 54321:i16
      %r = func.call @copy(%a):(i8)->i8
      func.call @put(%address,%r):(i16,i8)->() loc("transfer")
      return
    }
    func.func @run(%x:i8,%n:i8) {
      %one = arith.constant 1:i8
      %zero = arith.constant 0:i8
      cf.br ^loop(%x,%n:i8,i8)
    ^loop(%v:i8,%count:i8):
      %next=arith.subi %count,%one:i8
      %done=arith.cmpi eq,%next,%zero:i8
      cf.cond_br %done,^exit(%v:i8),^loop(%v,%next:i8,i8)
    ^exit(%out:i8):
      func.call @relay(%out):(i8)->()
      return
    }
    """
    layout = Semantics(
        parameters={"copy": ("temp",)},
        flow=Flow(outputs={("put", 0, 1): {54321: "level"}}, weak={("copy", 0)}),
    )
    result = execute(
        tmp_path,
        source,
        """
    static unsigned value;
    void put(uint16_t address,uint8_t data){ assert(address==54321);value=data; }
    int main(void){for(unsigned x=0;x<256;x++){run(x,7); assert(value==x);} }
    """,
        semantics=layout,
    )
    assert "void run(uint8_t level," in result.source
    assert "uint8_t copy(uint8_t level)" in result.source
    assert "void relay(uint8_t level)" in result.source
    assert result.source_map == emit(source).source_map


@pytest.mark.parametrize("other", ["%offset", "%x"])
def test_actuals_must_agree(other):
    result = emit(
        """
    func.func private @store(i8)
    func.func private @save(%i:i8) {
      func.call @store(%i):(i8)->()
      return
    }
    func.func @run(%x:i8,%b:i1) {
      %step=arith.constant 7:i8
      %offset=arith.muli %x,%step:i8 loc("idx")
      %s=arith.select %b,%offset,OTHER:i8
      func.call @save(%s):(i8)->()
      func.call @save(%offset):(i8)->()
      return
    }
    """.replace("OTHER", other),
        options=Options(inline=False),
        semantics=Semantics(
            parameters={"save": ("index",)},
            values={"idx": "channel_offset"},
            flow=Flow(origins={"idx"}, weak={("save", 0)}),
        ),
    )
    assert "channel_offset =" in result.source
    assert ("void save(uint8_t channel_offset)" in result.source) == (other == "%offset")


def test_storage_and_adjustments(tmp_path):
    source = """
    memref.global @p_lo : memref<1xi8> = dense<5>
    memref.global @p_hi : memref<1xi8> = dense<1>
    func.func private @pack(i8,i8)->i16
    func.func private @send(i16)
    func.func @run(%a:i8) {
      %i=arith.constant 0:index
      %low=memref.get_global @p_lo : memref<1xi8>
      %high=memref.get_global @p_hi : memref<1xi8>
      %lo=memref.load %low[%i]:memref<1xi8>
      %hi=memref.load %high[%i]:memref<1xi8>
      %base=func.call @pack(%lo,%hi):(i8,i8)->i16
      %d=arith.extui %a:i8 to i16
      %x=arith.addi %d,%base:i16
      %mask=arith.constant 511:i16
      %y=arith.andi %x,%mask:i16
      func.call @send(%y):(i16)->()
      return
    }
    """
    result = execute(
        tmp_path,
        source,
        """
    static unsigned expected;
    uint16_t pack(uint8_t lo,uint8_t hi){return hi*256u+lo;}
    void send(uint16_t v){assert(v==expected);}
    int main(void){for(unsigned i=0;i<256;i++){expected=(261+i)&511;run(i);}}
    """,
        options=Options(inline=False),
        semantics=Semantics(
            sinks={("send", 0): "p"}, flow=Flow(storage={"p_lo", "p_hi"}, joins={"pack"})
        ),
    )
    assert "run(uint8_t p_delta)" in result.source
    assert "p = pack(" in result.source


def test_opposing_updates():
    result = emit(
        """
    func.func private @put(i8)
    func.func @run(%x:i8,%y:i8,%test:i1){
      %a=arith.addi %y,%x:i8
      %b=arith.subi %x,%y:i8
      %r=arith.select %test,%a,%b:i8
      func.call @put(%r):(i8)->()
      return
    }
    """,
        semantics=Semantics(sinks={("put", 0): "level"}, flow=Flow()),
    )
    assert "run(uint8_t level_base, uint8_t level_delta," in result.source


def test_conflicting_sinks_and_keyword():
    source = """
    func.func private @put(i16,i8)
    func.func @run(%x:i8) {
      %a=arith.constant 1:i16
      %b=arith.constant 2:i16
      func.call @put(%a,%x):(i16,i8)->()
      func.call @put(%b,%x):(i16,i8)->()
      return
    }
    """
    for names in ({1: "left", 2: "right"}, {1: "int"}):
        result = emit(source, semantics=Semantics(flow=Flow(outputs={("put", 0, 1): names})))
        assert "run(uint8_t mlir_arg0)" in result.source
    for slots in ((0, 0), (1, 2)):
        with pytest.raises(ValueError, match="output operand"):
            emit(source, semantics=Semantics(flow=Flow(outputs={("put", *slots): {}})))


def test_authoritative_view_crosses_private_call():
    result = emit(
        """
    memref.global @bytes : memref<2xi8> = dense<7>
    func.func private @send(i8)
    func.func private @sub(%x:i8){
      func.call @send(%x):(i8)->()
      return
    }
    func.func @run(){
      %i=arith.constant 0:index
      %src=memref.get_global @bytes:memref<2xi8>
      %v=memref.load %src[%i]:memref<2xi8>
      func.call @sub(%v):(i8)->()
      return
    }
    """,
        semantics=Semantics(
            views={("bytes", 0): "waveform"},
            sinks={("send", 0): "data"},
            flow=Flow(views={"waveform"}),
        ),
    )
    assert "void sub(uint8_t waveform_1)" in result.source
    assert "send(waveform_1)" in result.source


def test_bad_join():
    with pytest.raises(ValueError, match="byte pair"):
        emit(
            """
        func.func private @widen(i8)->i16
        func.func @run(%x:i8)->i16 {
          %r=func.call @widen(%x):(i8)->i16
          return %r:i16
        }
        """,
            semantics=Semantics(flow=Flow(joins={"widen"})),
        )
