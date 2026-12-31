"""Execution contracts for shared continuations, closed arms and loop exits."""

from dataclasses import replace

import pytest
from test_generic_execution import execute

from deity_informant_emitc import Options, ir


def test_crossing_switch_joins(tmp_path):
    result = execute(
        tmp_path,
        """
        memref.global @bias : memref<1xi8> = dense<7>
        func.func @route(%x:i8,%y:i8) -> i8 {
          %index = arith.constant 0:index
          %ref = memref.get_global @bias : memref<1xi8>
          %one = arith.constant 1:i8
          %bit = arith.andi %y,%one :i8
          %odd = arith.cmpi eq,%bit,%one:i8
          cf.switch %x : i8, [default: ^left(%y:i8), 1:^check, 3:^left(%x:i8), 4:^right]
        ^check:
          cf.cond_br %odd, ^left(%one:i8), ^right
        ^left(%a:i8):
          %b = memref.load %ref[%index] : memref<1xi8>
          %c = arith.addi %a,%b:i8 loc("bias")
          cf.br ^join(%c:i8)
        ^right:
          %d = arith.subi %x,%one :i8
          cf.br ^join(%d:i8)
        ^join(%z:i8):
          %t = arith.xori %z,%y:i8
          return %t : i8
        }
        """,
        """
        int main(void) {
            for(unsigned x=0;x<256;++x) for(unsigned y=0;y<256;++y) {
                unsigned a = x==1 ? ((y & 1) ? 8 : 0) :
                             x==3 ? 10 : x==4 ? 3 : ((y+7)&255);
                assert(route(x,y)==(a^y));
            }
        }
        """,
    )
    assert result.pieces["route"] and "goto " not in result.source
    assert all(p not in result.header for p in result.pieces["route"])
    assert sum('"bias"' in loc for loc in result.source_map.values()) == 1


@pytest.mark.parametrize("shared", [True, False])
def test_nested_arm_live_out(tmp_path, shared):
    result = execute(
        tmp_path,
        """
        func.func @nested(%a:i1,%b:i1,%c:i1,%x:i8,%y:i8) -> i8 {
          %one = arith.constant 1:i8
          cf.cond_br %a, ^arm, ^end(%x,%y:i8,i8)
        ^arm:
          %v = arith.addi %x,%one:i8
          cf.cond_br %b, ^inner, ^skip
        ^inner:
          cf.cond_br %c, ^end(%v,%y:i8,i8), ^end(%y,%v:i8,i8)
        ^skip:
          cf.br ^end(%y,%x:i8,i8)
        ^end(%lo:i8,%hi:i8):
          %r = arith.subi %lo,%hi:i8
          return %r:i8
        }
        """,
        """
        int main(void) {
            for(unsigned i=0;i<8;++i) for(unsigned x=0;x<256;++x) {
                int a=i&1, b=i&2, c=i&4;
                assert(nested(a,b,c,x,7)==(uint8_t)(!a ? x-7 : !b ? 7-x :
                                                        c ? x+1-7 : 7-(x+1)));
            }
        }
        """,
        Options(shared_only=shared, reuse_temporaries=False),
    )
    if shared:
        assert not result.pieces
    else:
        assert result.pieces["nested"] and "struct " in result.source


def test_loop_exits_keep_iteration_order(tmp_path):
    result = execute(
        tmp_path,
        """
        memref.global @seen : memref<1xi8> = dense<0>
        func.func @count(%x:i8,%stop:i8) {
          %index = arith.constant 0:index
          %ref = memref.get_global @seen : memref<1xi8>
          %one = arith.constant 1:i8
          %zero = arith.constant 0:i8
          %empty = arith.cmpi eq,%x,%zero:i8
          cf.cond_br %empty, ^end, ^loop(%x:i8)
        ^loop(%v:i8):
          %done = arith.cmpi eq,%v,%stop:i8
          cf.cond_br %done,^end,^step
        ^step:
          memref.store %v,%ref[%index] : memref<1xi8>
          %next = arith.subi %v,%one:i8
          %more = arith.cmpi ne,%v,%one:i8
          cf.cond_br %more,^loop(%next:i8),^end
        ^end:
          return
        }
        """,
        """
        int main(void) {
            for(unsigned i=0;i<256;++i) for(unsigned j=0;j<256;++j) {
                seen[0]=0;
                count(i,j);
                assert(seen[0]==(!i || i==j ? 0 : j<i ? j+1 : 1));
            }
        }
        """,
    )
    assert result.pieces["count"] and "for (;;)" in result.source


@pytest.mark.parametrize("preserve", [False, True])
def test_immutable_address_and_mutable_live_in(tmp_path, preserve):
    result = execute(
        tmp_path,
        """
        memref.global constant @lut : memref<4xi8> = dense<[1,3,5,7]>
        memref.global @cell : memref<1xi8> = dense<11>
        func.func @lookup(%x:i8,%take:i1,%alternate:i1) -> i8 {
          %zero = arith.constant 0:index
          %offset = arith.constant 1:i8
          %base = arith.addi %x,%offset : i8
          %i = arith.index_castui %base : i8 to index
          %table = memref.get_global @lut : memref<4xi8>
          %delta = memref.load %table[%i] : memref<4xi8>
          %ref = memref.get_global @cell : memref<1xi8>
          %old = memref.load %ref[%zero] : memref<1xi8>
          memref.store %x,%ref[%zero]:memref<1xi8>
          cf.cond_br %take, ^check, ^merge
        ^check:
          memref.store %delta,%ref[%zero]:memref<1xi8>
          cf.cond_br %alternate, ^merge, ^other
        ^other:
          return %x:i8
        ^merge:
          %r=arith.addi %old,%delta:i8
          return %r:i8
        }
        """,
        """
        int main(void){
            assert(lookup(1,0,0)==16);
            assert(lookup(2,1,1)==8);
            assert(lookup(0,1,0)==0);
            assert(cell[0]==3);
            assert(lookup(0,0,0)==6);
        }
        """,
        Options(preserve_loads=preserve),
    )
    assert result.pieces["lookup"]
    if preserve:
        body = result.source.split("uint8_t lookup(", 1)[1]
        assert body.count("lut[") == 1
        assert body.index("lut[") < body.index("if (")


def test_iteration_predicate_exits(tmp_path):
    result = execute(
        tmp_path,
        """
        func.func private @step(i8)
        func.func @repeat(%n:i8,%inspect:i1,%stop:i8,%skip:i8) {
          %one = arith.constant 1:i8
          %zero = arith.constant 0:i8
          %empty = arith.cmpi eq,%n,%zero:i8
          cf.cond_br %empty,^end,^loop(%n:i8)
        ^loop(%i:i8):
          cf.cond_br %inspect,^check,^other
        ^check:
          %done = arith.cmpi eq,%i,%stop:i8
          cf.cond_br %done,^end,^record
        ^record:
          func.call @step(%i):(i8)->()
          %skip_now = arith.cmpi eq,%i,%skip:i8
          cf.cond_br %skip_now,^again,^latch
        ^again:
          func.call @step(%i):(i8)->()
          cf.br ^end
        ^other:
          func.call @step(%zero):(i8)->()
          %halt = arith.cmpi eq,%i,%skip:i8
          cf.cond_br %halt,^end,^latch
        ^latch:
          %next = arith.subi %i,%one:i8
          %more = arith.cmpi ne,%i,%one:i8
          cf.cond_br %more,^loop(%next:i8),^end
        ^end:
          return
        }
        """,
        """
        static unsigned total;
        void step(uint8_t x) { total=total*31u+x+1u; }
        int main(void) {
            for(unsigned n=0;n<12;n++) for(unsigned stop=0;stop<14;stop++)
            for(unsigned skip=0;skip<14;skip++) for(unsigned check=0;check<2;check++) {
                total=0;
                repeat(n,check,stop,skip);
                unsigned actual=total;
                total=0;
                for(unsigned i=n;i && (!check || i!=stop);--i) {
                    step(check ? i : 0);
                    if(!check && i==skip) break;
                    if(check && i==skip) { step(i); break; }
                }
                assert(actual==total);
            }
        }
        """,
    )
    assert result.source.count("static inline bool") >= 2


def test_terminal_loop_has_independent_entry(tmp_path):
    execute(
        tmp_path,
        """
        func.func private @advance(i8) -> i1
        func.func @ready(%start:i1,%n:i8,%abort:i1) -> i1 {
          %no = arith.constant false
          cf.cond_br %start,^loop,^empty
        ^loop:
          %again = func.call @advance(%n):(i8)->i1
          cf.cond_br %again,^loop,^choose
        ^choose:
          cf.cond_br %abort,^cancel,^accept
        ^cancel:
          return %again:i1
        ^accept:
          return %start:i1
        ^empty:
          return %no:i1
        }
        """,
        """
        static unsigned count;
        bool advance(uint8_t n) { return ++count < n; }
        int main(void) {
            assert(!ready(false,7,false) && count==0);
            assert(ready(true,7,false) && count==7);
            count=0;
            assert(!ready(true,5,true) && count==5);
        }
        """,
    )


def test_shared_predicate_survives_enclosing_cut(tmp_path):
    execute(
        tmp_path,
        """
        func.func @choose(%a:i1,%b:i1,%c:i1,%d:i1) -> i1 {
          cf.cond_br %a, ^left, ^right
        ^left:
          cf.cond_br %b, ^middle, ^other
        ^right:
          cf.cond_br %c, ^middle, ^tail
        ^other:
          return %c:i1
        ^middle:
          cf.cond_br %d, ^tail, ^early
        ^early:
          return %a:i1
        ^tail:
          cf.cond_br %b, ^one, ^two
        ^one:
          return %d:i1
        ^two:
          return %a:i1
        }
        """,
        """
        int main(void){
            for(unsigned i=0;i<16;i++){
                bool a=i&1,b=i&2,c=i&4,d=i&8;
                bool tail=b ? d : a, middle=d ? tail : a;
                assert(choose(a,b,c,d)==(a ? (b ? middle : c) : (c ? middle : tail)));
            }
        }
        """,
    )


def test_redirected_switch_survives_copy():
    module = ir.parse("""
        func.func @route(%key:i8,%x:i8,%y:i8) -> i8 {
          cf.switch %key : i8, [default: ^a(%x:i8), 3:^b(%y:i8), 5:^a(%y:i8)]
        ^a(%v:i8):
          return %v : i8
        ^b(%w:i8):
          return %w : i8
        }
        """)
    entry, left, right = module.regions[0][0].ops[0].regions[0]
    switch = entry.ops[-1]
    key, x, y = (arg for arg, _ in entry.args)
    moved = switch.redirect(left.name, lambda _, args: "call" + args[0])
    assert moved.args == [key, y]
    assert moved.types == (["i8", "i8"], [])
    assert replace(moved).edges() == [
        ("call" + x, [], None),
        (right.name, [1], 3),
        ("call" + y, [], 5),
    ]
    assert switch.edges() == [(left.name, [1], None), (right.name, [2], 3), (left.name, [3], 5)]
