"""Execute checked record layouts, wrapped selectors and mixed byte accesses."""

import pytest
from test_generic_execution import execute

from deity_informant_emitc import Options, Semantics, emit

LAYOUT = Semantics(records={"storage": ("rows", ("level", "mode"))})
STORAGE = """
memref.global @first : memref<1xi8> = dense<11>
memref.global @storage : memref<256xi8> = dense<0>
memref.global @last : memref<1xi8> = dense<22>
"""
ACCESS = """
func.func @change(%selector:i8,%value:i8) -> i8 {
    %ref = memref.get_global @storage : memref<256xi8>
    %one = arith.constant 1:i8
    %field = arith.constant 1:i16
    %base = arith.shli %selector,%one:i8
    %wide = arith.extui %base:i8 to i16
    %sum = arith.addi %field,%wide:i16 loc("field-offset")
    %lo = arith.index_castui %base:i8 to index
    %hi = arith.index_castui %sum:i16 to index
    memref.store %value,%ref[%lo]:memref<256xi8> loc("level")
    %x = memref.load %ref[%lo]:memref<256xi8>
    %next = arith.addi %x,%one:i8
    memref.store %next,%ref[%hi]:memref<256xi8> loc("mode")
    return %next:i8
}
func.func @raw(%address:i8,%value:i8) -> i8 {
    %ref = memref.get_global @storage : memref<256xi8>
    %i = arith.index_castui %address:i8 to index
    %x = memref.load %ref[%i]:memref<256xi8>
    memref.store %value,%ref[%i]:memref<256xi8>
    return %x:i8
}
"""


@pytest.mark.parametrize("inline", [False, True])
def test_wrapped_selector_and_raw_storage(tmp_path, inline):
    result = execute(
        tmp_path,
        STORAGE + ACCESS,
        """
        int main(void) {
            assert(offsetof(struct mlir_state, rows)==1);
            assert(offsetof(struct mlir_state, last)==257);
            assert(sizeof(mlir_state)==258);
            for (unsigned i=0;i<256;i++) {
                assert(change(i,i) == (uint8_t)(i+1));
                assert(mlir_state.rows[i%128].level==i);
                assert(mlir_state.rows[i%128].mode==(uint8_t)(i+1));
                assert(raw(i*2,65)==i && mlir_state.rows[i%128].level==65);
                assert(raw(i*2+1,66)==(uint8_t)(i+1) && mlir_state.rows[i%128].mode==66);
            }
            assert(mlir_state.first==11 && mlir_state.last==22);
        }
        """,
        Options(group_state=True, scalarize=True, inline=inline),
        semantics=LAYOUT,
    )
    assert "mlir_state.rows[" in result.source
    assert ".level" in result.source and ".mode" in result.source
    assert "((unsigned char *)&mlir_state.rows)" in result.source
    assert "<<" not in result.source
    assert any({'"mode"', '"field-offset"'} <= set(loc) for loc in result.source_map.values())


def test_distinct_fields_across_arms(tmp_path):
    result = execute(
        tmp_path,
        STORAGE + """
        func.func @pick(%i:i8, %test:i1,%val:i8) {
            %ref = memref.get_global @storage : memref<256xi8>
            %one = arith.constant 1:i8
            %three = arith.constant 3:i8
            %base = arith.shli %i,%one:i8
            %plus = arith.addi %base,%one:i8
            %alt = arith.addi %base,%three:i8
            %a = arith.index_castui %base:i8 to index
            %b = arith.index_castui %plus:i8 to index
            %c = arith.index_castui %alt:i8 to index
            cf.cond_br %test,^low,^high
        ^low:
            memref.store %val,%ref[%a]:memref<256xi8>
            cf.br ^end
        ^high:
            memref.store %val,%ref[%b]:memref<256xi8>
            cf.br ^end
        ^end:
            memref.store %i,%ref[%c]:memref<256xi8>
            return
        }
        """,
        """
        int main(void) {
            for (unsigned i=0;i<256;i++) {
                pick(i,true,12);
                pick(i,false,34);
                assert(mlir_state.rows[i%128].level==12);
                assert(mlir_state.rows[i%128].mode==34);
                assert(mlir_state.rows[(i+1)%128].mode==i);
            }
        }
        """,
        Options(group_state=True, outline=False),
        semantics=LAYOUT,
    )
    assert "unsigned char *" not in result.source


def test_initializers_and_constant_rows(tmp_path):
    result = execute(
        tmp_path,
        """
        memref.global @a : memref<8xi8> = dense<[1,2,3,4,5,6,7,8]>
        memref.global @b : memref<8xi8> = dense<[8,7,6,5,4,3,2,1]>
        func.func @read_both() -> i8 {
            %index = arith.constant 5:index
            %a = memref.get_global @a : memref<8xi8>
            %b = memref.get_global @b : memref<8xi8>
            %x = memref.load %a[%index]:memref<8xi8>
            %y = memref.load %b[%index]:memref<8xi8>
            %r = arith.subi %x,%y:i8
            return %r:i8
        }
        """,
        """
        int main(void) {
            assert(mlir_state.pairs[2].right == 6);
            assert(mlir_state.quads[1].second == 3);
            assert(read_both()==3);
        }
        """,
        Options(group_state=True),
        semantics=Semantics(
            records={
                "a": ("pairs", ("left", "right")),
                "b": ("quads", ("first", "second", "third", "fourth")),
            }
        ),
    )
    assert "pairs[2].right" in result.source
    assert "quads[1].second" in result.source


@pytest.mark.parametrize(
    "layout",
    [
        ("first", ("a", "b")),
        ("rows", ()),
        ("rows", ("x", "x")),
        ("rows", ("x", "y", "z")),
        ("rows", ("int", "b")),
    ],
)
def test_invalid_record_names_and_lengths(layout):
    with pytest.raises(ValueError, match="record|symbol"):
        emit(
            STORAGE,
            options=Options(group_state=True),
            semantics=Semantics(records={"storage": layout}),
        )


@pytest.mark.parametrize("storage", ["memref<5xi8>", "memref<2x2xi8>", "memref<4xi16>"])
def test_invalid_record_storage(storage):
    program = f"memref.global @storage : {storage} = dense<0>"
    with pytest.raises(ValueError, match="record storage"):
        emit(program, options=Options(group_state=True), semantics=LAYOUT)
