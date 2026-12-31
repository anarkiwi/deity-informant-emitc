"""Execute named address, storage and update expressions under strict C99."""

import pytest
from test_generic_execution import execute

from deity_informant_emitc import Options, Semantics, emit

ACCESS = """
memref.global @ram : memref<260xi8> = dense<0>
func.func private @put(i16,i16)
func.func @tick(%i:i8) -> i8 {
    %start = arith.constant 4:i16
    %wide = arith.extui %i : i8 to i16
    %sum = arith.addi %wide, %start:i16
    %idx = arith.index_castui %sum : i16 to index
    %ram = memref.get_global @ram : memref<260xi8>
    %one = arith.constant 1:i8
    %old = memref.load %ram[%idx] : memref<260xi8> loc("read")
    %v = arith.subi %old,%one:i8 loc("dec")
    memref.store %v,%ram[%idx] : memref<260xi8> loc("write")
    %port = arith.constant 65530:i16
    %addr = arith.addi %wide,%port:i16
    func.call @put(%addr,%port):(i16,i16)->() loc("indexed")
    func.call @put(%port,%start):(i16,i16)->()
    return %v:i8
}
"""
NAMES = Semantics({("put", 0): {65530: "PORT"}}, {("ram", 4): "ticks"})


@pytest.mark.parametrize("preserve", [False, True])
def test_aliases_and_rollover(tmp_path, preserve):
    result = execute(
        tmp_path,
        ACCESS,
        """
        static unsigned i;
        void put(uint16_t a, uint16_t v) {
            if (v == 4) assert(a == 65530);
            else assert(v == 65530 && a == (uint16_t)(65530 + i));
        }
        int main(void) {
            for (i = 0; i < 256; i++) {
                assert(tick(i) == 255);
                assert(mlir_state.ram[4+i] == 255);
            }
            assert(!mlir_state.ram[3]);
        }
        """,
        Options(group_state=True, preserve_loads=preserve),
        semantics=NAMES,
    )
    assert "put(mlir_arg0 + PORT, 65530u)" in result.source
    assert "put(PORT, 4u)" in result.source
    assert "ticks[mlir_arg0]" in result.source
    assert ("--ticks[" in result.source) != preserve
    if not preserve:
        line = next(i for i, s in enumerate(result.source.splitlines(), 1) if "--ticks" in s)
        assert {'"read"', '"dec"', '"write"'} <= set(result.source_map[line])


@pytest.mark.parametrize("name", ["break", "a+b", "ram", "mlir_v1", "block0", "PORT"])
def test_reject_conflicts(name):
    with pytest.raises(ValueError, match="name|symbol"):
        emit(ACCESS, semantics=Semantics(NAMES.addresses, {("ram", 4): name}))


def test_view_bounds_and_wrap():
    with pytest.raises(ValueError, match="invalid view"):
        emit(ACCESS, semantics=Semantics(views={("ram", 260): "bad"}))
    wide = ACCESS.replace("260x", "65536x").replace("constant 4:", "constant 65535:")
    result = emit(wide, semantics=Semantics(views={("ram", 65535): "last"}))
    assert "last[" not in result.source


def test_single_use_update_and_distinct_subscripts(tmp_path):
    program = """
    memref.global @a : memref<2xi8> = dense<255>
    func.func @update() {
      %a = memref.get_global @a : memref<2xi8>
      %i = arith.constant 0 : index
      %j = arith.constant 1 : index
      %one = arith.constant 1 : i8
      %old = memref.load %a[%i] : memref<2xi8>
      %x = arith.addi %old,%one : i8
      memref.store %x,%a[%i] : memref<2xi8>
      %again = memref.load %a[%i] : memref<2xi8>
      %y = arith.addi %again,%one : i8
      memref.store %y,%a[%j] : memref<2xi8>
      return
    }
    """
    result = execute(tmp_path, program, "int main(void){ update(); assert(!a[0] && a[1]==1); }")
    assert result.source.count("++") == 1
