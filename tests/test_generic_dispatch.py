"""Execution checks for selection and counted loop emission."""

import pytest

from test_generic_execution import DESCENDING, execute


@pytest.mark.parametrize("first", [0, 2, 254])
def test_unit_stride_countdown(tmp_path, first):
    program = DESCENDING.replace("15 :", f"{first} :").replace("7 :", "1 :")
    result = execute(
        tmp_path,
        program,
        """
        static int remaining = START;
        void visit(uint8_t x) { assert(remaining-- == x); }
        int main(void) { walk(); assert(remaining == -1); }
        """.replace("START", str(first)),
    )
    assert "-- > 0u;)" in result.source


def test_switch_literals_forwarded_as_selector(tmp_path):
    result = execute(
        tmp_path,
        """
        func.func @route(%x:i8) -> i8 {
            %one = arith.constant 1:i8 loc("low")
            %hi = arith.constant 255:i8 loc("high")
            %middle = arith.constant 128:i8 loc("middle")
            cf.switch %x:i8, [
                default: ^else,
                1: ^join(%one, %one:i8,i8),
                128: ^join(%middle, %one:i8,i8),
                255: ^join(%hi, %one:i8,i8)
            ] loc("switch")
        ^else:
            return %x : i8
        ^join(%v:i8, %offset:i8):
            %next = arith.addi %v, %offset:i8
            return %next : i8
        }
        """,
        """
        int main(void) {
            for (unsigned x=0;x<256;++x) {
                unsigned increment = x==1 || x==128 || x==255;
                assert(route(x) == ((x+increment)&255));
            }
        }
        """,
    )
    assert "goto " not in result.source
    assert "case 1u:\n    case 128u:\n    case 255u: {" in result.source
    assert any(
        {'"switch"', '"low"', '"middle"', '"high"'} <= set(loc)
        for loc in result.source_map.values()
    )


def test_distinct_fork_predicates_and_entry_arguments(tmp_path):
    result = execute(
        tmp_path,
        """
        func.func private @visit(i8)
        func.func @repeat(%direct:i1,%alternate:i1,%choose:i1,%a:i1,%b:i1) -> i8 {
            %zero = arith.constant 0:i8
            %one = arith.constant 1:i8
            %three = arith.constant 3:i8
            cf.br ^loop(%three:i8)
        ^loop(%i:i8):
            cf.cond_br %direct, ^arm(%i:i8), ^other
        ^other:
            cf.cond_br %alternate, ^arm(%zero:i8), ^latch
        ^arm(%value:i8):
            func.call @visit(%value):(i8)->() loc("record")
            cf.cond_br %choose, ^left, ^right
        ^left:
            cf.cond_br %a, ^end, ^latch
        ^right:
            cf.cond_br %b, ^latch, ^end
        ^latch:
            %next = arith.subi %i,%one:i8
            %done = arith.cmpi eq,%i,%one:i8
            cf.cond_br %done, ^end, ^loop(%next:i8)
        ^end:
            return %i:i8
        }
        """,
        """
        static unsigned total;
        void visit(uint8_t value) { total = total * 10u + value + 1u; }
        int main(void) {
            for (unsigned x=0;x<32;++x) {
                bool direct=x&1, alternate=x&2, choose=x&4, a=x&8, b=x&16;
                bool stop = (direct||alternate) && (choose ? a : !b);
                total=0;
                assert(repeat(direct,alternate,choose,a,b) == (stop ? 3 : 1));
                assert(total == (direct ? (stop ? 4 : 432) : alternate ? (stop ? 1 : 111) : 0));
            }
        }
        """,
    )
    assert "static inline bool" in result.source
    assert sum('"record"' in loc for loc in result.source_map.values()) == 1


def test_switch_preserves_width_and_single_evaluation(tmp_path):
    result = execute(
        tmp_path,
        """
        func.func private @selector(i8) -> i8
        func.func @wide(%x:i8) -> i16 {
            %v = func.call @selector(%x):(i8)->i8
            %a = arith.constant -1:i16
            %b = arith.constant -2:i16
            %one = arith.constant 1:i16
            cf.switch %v:i8, [default:^join(%one:i16), 254:^join(%b:i16), 255:^join(%a:i16)]
        ^join(%answer:i16):
            return %answer:i16
        }
        """,
        """
        static unsigned calls;
        uint8_t selector(uint8_t x) { ++calls; return x; }
        int main(void) {
            for (unsigned x=0;x<256;++x) {
                assert(wide(x)==(x<254 ? 1u : 0xff00u+x));
                assert(calls==x+1);
            }
        }
        """,
    )
    assert "switch (" in result.source
