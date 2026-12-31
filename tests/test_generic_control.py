"""Structured control, edge copies and shared side-effect placement."""

import pytest

from test_generic_execution import execute
from deity_informant_emitc import Options


@pytest.mark.parametrize("structured", [True, False])
def test_short_circuit_loop(tmp_path, structured):
    result = execute(
        tmp_path,
        """
        func.func @steps(%enter:i1, %x:i8) -> i8 {
          %one = arith.constant 1 : i8
          %zero = arith.constant 0 : i8
          %start = arith.constant 3 : i8
          cf.cond_br %enter, ^test, ^count(%start : i8)
        ^test:
          %ok = arith.cmpi eq, %x, %zero : i8
          cf.cond_br %ok, ^count(%start : i8), ^direct
        ^count(%v:i8):
          %next = arith.subi %v, %one : i8
          %done = arith.cmpi eq, %v, %one : i8
          cf.cond_br %done, ^finish(%v : i8), ^count(%next : i8)
        ^direct:
          cf.br ^finish(%x : i8)
        ^finish(%r:i8):
          return %r : i8
        }
        """,
        """
        int main(void) {
            for (unsigned i=0; i<256; ++i) {
                assert(steps(0,i)==1);
                assert(steps(1,i)==(i ? i : 1));
            }
        }
        """,
        Options(structured=structured),
    )
    if structured:
        assert "goto " not in result.source and "do {" not in result.source
        assert "&&" in result.source or "||" in result.source


def test_shared_stores_snapshot_condition(tmp_path):
    result = execute(
        tmp_path,
        """
        memref.global @cell : memref<1xi8> = dense<0>
        func.func @write(%x:i8) -> i8 {
          %index = arith.constant 0 : index
          %ref = memref.get_global @cell : memref<1xi8>
          %previous = memref.load %ref[%index] : memref<1xi8>
          %less = arith.cmpi ult, %previous, %x : i8
          cf.cond_br %less, ^then, ^else
        ^then:
          %a = memref.get_global @cell : memref<1xi8>
          memref.store %x, %a[%index] : memref<1xi8> loc("first")
          %one=arith.constant 1 : i8
          return %one : i8
        ^else:
          %b = memref.get_global @cell : memref<1xi8>
          memref.store %x, %b[%index] : memref<1xi8> loc("second")
          %two=arith.constant 2 : i8
          return %two : i8
        }
        """,
        """
        int main(void) {
            assert(write(6)==1 && cell[0]==6);
            assert(write(3)==2 && cell[0]==3);
            assert(write(3)==2 && cell[0]==3);
        }
        """,
    )
    assert sum({'"first"', '"second"'} <= set(locs) for locs in result.source_map.values()) == 1
    assert "} else {" not in result.source


def test_switch_shared_arms_and_loop_exit(tmp_path):
    result = execute(
        tmp_path,
        """
        func.func @route(%x:i8, %y:i8) -> i8 {
          %one = arith.constant 1 : i8
          cf.switch %x : i8, [default: ^else, 5: ^a, 7: ^a, 9: ^other]
        ^else:
          %next = arith.addi %y,%one : i8
          cf.br ^count(%next : i8)
        ^a:
          %less = arith.cmpi ult, %x,%y : i8
          cf.cond_br %less, ^b, ^count(%x : i8)
        ^b:
          cf.br ^count(%y : i8)
        ^other:
          return %y : i8
        ^count(%n:i8):
          %done = arith.cmpi ule, %n, %x : i8
          %v = arith.subi %n, %one : i8
          cf.cond_br %done, ^exit, ^count(%v : i8)
        ^exit:
          return %n : i8
        }
        """,
        """
        int main(void) {
            for (unsigned x=0; x<256; ++x) {
                for (unsigned y=0; y<256; ++y) {
                    unsigned z = (y + 1) & 255;
                    unsigned expected = x==9 ? y : (x==5 || x==7 || x<z ? x : z);
                    assert(route(x,y)==expected);
                }
            }
        }
        """,
    )
    assert "goto " not in result.source
    assert "case 5u:" in result.source and "case 7u:" in result.source


def test_distinct_edge_arguments_must_survive(tmp_path):
    execute(
        tmp_path,
        """
        func.func @choose(%a:i1,%b:i1) -> i8 {
          %zero = arith.constant 0 : i8
          %one = arith.constant 1 : i8
          %two = arith.constant 2 : i8
          cf.cond_br %a, ^test, ^join(%zero : i8)
        ^test:
          cf.cond_br %b, ^join(%one : i8), ^join(%two : i8)
        ^join(%v:i8):
          return %v : i8
        }
        """,
        "int main(void){assert(choose(0,1)==0 && choose(1,1)==1 && choose(1,0)==2);}",
    )


def test_join_equivalent_store_tails(tmp_path):
    result = execute(
        tmp_path,
        """
        memref.global @state : memref<1xi8> = dense<1>
        func.func @step(%flag:i1,%x:i8) {
            %zero = arith.constant 0:index
            %one = arith.constant 1:i8
            cf.cond_br %flag,^left,^right
        ^left:
            %p = memref.get_global @state : memref<1xi8>
            %u = arith.addi %x,%one:i8
            %a = arith.xori %u,%x:i8
            memref.store %a,%p[%zero] : memref<1xi8> loc("add")
            return
        ^right:
            %q = memref.get_global @state : memref<1xi8>
            %v = arith.subi %x,%one:i8
            %b = arith.xori %v,%x:i8
            memref.store %b,%q[%zero] : memref<1xi8> loc("sub")
            return
        }
        """,
        """
        int main(void){
            for(unsigned i=0;i<256;++i){
                step(1,i);assert(state[0]==(uint8_t)((i+1)^i));
                step(0,i);assert(state[0]==(uint8_t)((i-1)^i));
            }
        }
        """,
    )
    assert result.source.count("state[0] =") == 1
    assert any({'"add"', '"sub"'} <= set(loc) for loc in result.source_map.values())


def test_switch_coalesces_void_exits(tmp_path):
    result = execute(
        tmp_path,
        """
        memref.global @state : memref<1xi8> = dense<0>
        func.func @run(%x:i8){
            cf.switch %x:i8, [default:^save, 2:^first, 3:^second]
        ^first:
            return
        ^second:
            return
        ^save:
            %index=arith.constant 0:index
            %p=memref.get_global @state:memref<1xi8>
            memref.store %x,%p[%index]:memref<1xi8>
            return
        }
        """,
        "int main(void){run(1);run(2);run(3);assert(state[0]==1);run(4);assert(state[0]==4);}",
    )
    assert "case 2u:\n    case 3u:" in result.source


def test_secondary_switch_join_falls_through(tmp_path):
    result = execute(
        tmp_path,
        """
        memref.global @state : memref<1xi8> = dense<0>
        func.func @dispatch(%x:i8) -> i8 {
            %i=arith.constant 0:index
            %p=memref.get_global @state:memref<1xi8>
            %one=arith.constant 1:i8
            cf.switch %x:i8,[default:^leave,1:^start,2:^append,3:^common]
        ^start:
            memref.store %x,%p[%i]:memref<1xi8>
            cf.br ^common
        ^append:
            memref.store %x,%p[%i]:memref<1xi8>
            cf.br ^leave
        ^common:
            %v=memref.load %p[%i]:memref<1xi8>
            %next=arith.addi %v,%one:i8
            memref.store %next,%p[%i]:memref<1xi8>
            cf.br ^leave
        ^leave:
            %r=memref.load %p[%i]:memref<1xi8>
            return %r:i8
        }
        """,
        """
        int main(void) {
            assert(dispatch(1)==2);
            assert(dispatch(3)==3);
            assert(dispatch(4)==3);
            assert(dispatch(2)==2);
        }
        """,
        Options(outline=False),
    )
    assert "goto " not in result.source
    assert "fall through" in result.source


def test_shared_load_call_keeps_old_predicate(tmp_path):
    result = execute(
        tmp_path,
        """
        memref.global @state : memref<1xi8> = dense<0>
        func.func private @change(i8) -> i8
        func.func @decide(%x:i8) -> i16 {
            %zero = arith.constant 0:index
            %before = memref.get_global @state : memref<1xi8>
            %value = memref.load %before[%zero]: memref<1xi8>
            %less = arith.cmpi ult,%value,%x:i8
            cf.cond_br %less,^low,^high
        ^low:
            %p = memref.get_global @state : memref<1xi8>
            %u = memref.load %p[%zero]: memref<1xi8>
            %l = func.call @change(%u):(i8)->i8 loc("first")
            %lo = arith.extui %l:i8 to i16
            %a = arith.addi %lo,%lo:i16
            return %a:i16
        ^high:
            %q = memref.get_global @state : memref<1xi8>
            %v = memref.load %q[%zero]: memref<1xi8>
            %xw = arith.extui %x:i8 to i16
            %h = func.call @change(%v):(i8)->i8 loc("second")
            %hi = arith.extui %h:i8 to i16
            %b = arith.subi %hi,%xw:i16
            return %b:i16
        }
        """,
        """
        unsigned calls;
        uint8_t change(uint8_t v){++calls;state[0]++;return v+1;}
        int main(void){
            assert(decide(1)==2);
            assert(decide(1)==1);
            assert(calls==2 && state[0]==2);
        }
        """,
    )
    assert result.source.count("change(") == 2
    assert any({'"first"', '"second"'} <= set(loc) for loc in result.source_map.values())


def test_short_circuit_preserves_operator_grouping(tmp_path):
    result = execute(
        tmp_path,
        """
        func.func @logic(%a:i1,%b:i1,%c:i1) -> i1 {
            cf.cond_br %a,^c,^b
        ^b:
            cf.cond_br %b,^c,^no
        ^c:
            cf.cond_br %c,^yes,^no
        ^yes:
            %one=arith.constant true
            return %one:i1
        ^no:
            %zero=arith.constant false
            return %zero:i1
        }
        """,
        """
        int main(void){
            for(unsigned i=0;i<8;++i){
                int a=i&1, b=i&2, c=i&4;
                assert(logic(a,b,c)==((a||b)&&c));
            }
        }
        """,
    )
    assert result.source.count("if (") == 1
    assert "||" in result.source and "&&" in result.source


def test_switch_literal_default(tmp_path):
    result = execute(
        tmp_path,
        """
        memref.global @seen : memref<1xi8> = dense<0>
        func.func @classify(%x:i8) -> i8 {
            %i=arith.constant 0:index
            %p=memref.get_global @seen:memref<1xi8>
            %k=arith.constant 17:i8
            %v=arith.constant 23:i8
            cf.switch %x:i8,[default:^other,1:^one,2:^two]
        ^one:
            memref.store %x,%p[%i]:memref<1xi8>
            cf.br ^leave(%k:i8)
        ^two:
            memref.store %v,%p[%i]:memref<1xi8>
            cf.br ^leave(%k:i8)
        ^other:
            cf.br ^leave(%x:i8)
        ^leave(%r:i8):
            return %r:i8
        }
        """,
        """
        int main(void){
            assert(classify(1)==17 && seen[0]==1);
            assert(classify(2)==17 && seen[0]==23);
            assert(classify(4)==4 && seen[0]==23);
        }
        """,
    )
    assert result.source.count("17u") == 1


def test_guarded_count_and_else_if(tmp_path):
    result = execute(
        tmp_path,
        """
        memref.global @seen : memref<1xi8> = dense<0>
        func.func @record(%x:i8) -> i8 {
            %i=arith.constant 0:index
            %p=memref.get_global @seen:memref<1xi8>
            %z=arith.constant 0:i8
            %one=arith.constant 1:i8
            %a=arith.cmpi eq,%x,%z:i8
            cf.cond_br %a,^first,^second
        ^first:
            memref.store %one,%p[%i]:memref<1xi8>
            cf.br ^end
        ^second:
            %b=arith.cmpi eq,%x,%one:i8
            cf.cond_br %b,^save,^end
        ^save:
            memref.store %z,%p[%i]:memref<1xi8>
            cf.br ^end
        ^end:
            %changed=arith.cmpi ugt,%x,%one:i8
            cf.cond_br %changed,^write,^finish(%z:i8)
        ^write:
            memref.store %x,%p[%i]:memref<1xi8>
            cf.br ^finish(%one:i8)
        ^finish(%count:i8):
            return %count:i8
        }
        """,
        """
        int main(void){
            assert(!record(0) && seen[0]==1);
            assert(!record(1) && seen[0]==0);
            assert(record(2)==1 && seen[0]==2);
        }
        """,
        Options(outline=False),
    )
    assert "} else if (" in result.source


def test_tail_call_reads_before_clobber(tmp_path):
    result = execute(
        tmp_path,
        """
        memref.global @g : memref<1xi8> = dense<3>
        func.func private @update(i8) -> i8
        func.func @read() -> i8 {
            %zero = arith.constant 0 : index
            %p = memref.get_global @g : memref<1xi8>
            %value = memref.load %p[%zero] : memref<1xi8>
            cf.br ^next
        ^next:
            %r = func.call @update(%value) : (i8) -> i8
            return %r : i8
        }
        """,
        """
        uint8_t update(uint8_t x) { ++g; return x; }
        int main(void) { assert(read() == 3); assert(g == 4); }
        """,
        Options(scalarize=True),
    )
    assert "return update(g);" in result.source


@pytest.mark.parametrize("scalar", [True, False])
def test_common_write_preserves_branch_input(tmp_path, scalar):
    result = execute(
        tmp_path,
        """
        memref.global @g : memref<1xi8> = dense<1>
        func.func @pick(%a:i8, %b:i8) -> i8 {
            %index = arith.constant 0 : index
            %zero = arith.constant 0 : i8
            %p = memref.get_global @g : memref<1xi8>
            %value = memref.load %p[%index] : memref<1xi8>
            %wide = arith.extui %value : i8 to i16
            %other = arith.extui %zero : i8 to i16
            %test = arith.cmpi eq,%wide,%other : i16
            cf.cond_br %test, ^left, ^right
        ^left:
            memref.store %zero, %p[%index] : memref<1xi8>
            return %a : i8
        ^right:
            memref.store %zero, %p[%index] : memref<1xi8>
            return %b : i8
        }
        """,
        """
        int main(void) {
            assert(pick(3,4) == 4);
            assert(pick(3,4) == 3);
        }
        """,
        Options(scalarize=scalar),
    )
    assert result.source.count("g = 0u;" if scalar else "g[0] = 0u;") == 1


def test_boolean_switch_shared_loop_initializer(tmp_path):
    result = execute(
        tmp_path,
        """
        func.func private @visit(i8)
        func.func @choose(%flag:i1) {
            %one = arith.constant 1:i8
            %two = arith.constant 2:i8
            %zero = arith.constant 0:i8
            %delta = arith.constant -1:i8
            cf.switch %flag:i1, [default:^a, 1:^b]
        ^a:
            func.call @visit(%zero):(i8)->()
            cf.br ^count(%one:i8)
        ^b:
            func.call @visit(%two):(i8)->()
            cf.br ^count(%one:i8)
        ^count(%v:i8):
            func.call @visit(%v):(i8)->()
            %next = arith.addi %v,%delta:i8
            %done = arith.cmpi eq,%v,%zero:i8
            cf.cond_br %done, ^exit, ^count(%next:i8)
        ^exit:
            return
        }
        """,
        """
        unsigned n;
        void visit(uint8_t x) {
            static const uint8_t expected[] = {0,1,0,2,1,0};
            assert(n < 6 && x == expected[n++]);
        }
        int main(void) { choose(false); choose(true); assert(n == 6); }
        """,
        Options(outline=False),
    )
    assert "for (uint8_t" in result.source


@pytest.mark.parametrize(
    "comparison,limit,shift,expected",
    [
        ("slt,%x,%n", -1, 1, ("<", 64)),
        ("sge,%x,%n", -3, 2, (">=", 32)),
        ("sle,%x,%n", -1, 0, ("<=", 128)),
        ("sle,%n,%x", 0, 0, (">=", 128)),
        ("slt,%x,%n", -2, 1, ("<", None)),
        ("sgt,%x,%n", 0, 1, (">", None)),
    ],
)
def test_shifted_sign(tmp_path, comparison, limit, shift, expected):
    operator, mask = expected
    result = execute(
        tmp_path,
        f"""
        func.func @choose(%v:i8) -> i1 {{
            %k = arith.constant {shift}:i8
            %n = arith.constant {limit}:i8
            %x = arith.shli %v,%k:i8
            %test = arith.cmpi {comparison}:i8
            return %test:i1
        }}
        """,
        f"""
        int main(void) {{
            for (int i=0; i<256; ++i) {{
                int v = (i << {shift}) & 255;
                if (v > 127) v -= 256;
                assert(choose(i) == (v {operator} {limit}));
            }}
        }}
        """,
    )
    if mask:
        assert f"& 0x{mask:02x}u" in result.source


def test_single_copy_selection(tmp_path):
    result = execute(
        tmp_path,
        """
        func.func @pick(%test:i1, %a:i8, %b:i8) -> i8 {
            %sum = arith.addi %a, %b : i8
            %n = arith.constant 5 : i8
            cf.cond_br %test, ^join(%sum:i8), ^join(%n:i8) loc("choice")
        ^join(%value:i8):
            return %value : i8
        }
    """,
        """
        int main(void) {
            assert(pick(0,5,10) == 5);
            assert(pick(1,5,10) == 15);
            assert(pick(1,255,1) == 0);
        }
    """,
    )
    assert " ? " in result.source
    assert any('"choice"' in origins for origins in result.source_map.values())


def test_exit_copy_of_local_result(tmp_path):
    execute(
        tmp_path,
        """
        func.func private @pair(%x:i8) -> (i8,i8) {
            %one = arith.constant 1 : i8
            %y = arith.addi %x,%one : i8
            return %x,%y : i8,i8
        }
        func.func @last(%n:i8) -> i8 {
            %one = arith.constant 1 : i8
            cf.br ^loop(%n:i8)
        ^loop(%x:i8):
            %pair:2 = func.call @pair(%x) : (i8) -> (i8,i8)
            %next = arith.subi %x,%one : i8
            %done = arith.cmpi eq,%x,%one : i8
            cf.cond_br %done, ^exit(%pair#1:i8), ^loop(%next:i8)
        ^exit(%result:i8):
            return %result : i8
        }
        """,
        "int main(void) { assert(last(3) == 2); }",
    )


def test_choice_preserves_declared_type(tmp_path):
    result = execute(
        tmp_path,
        """
        memref.global @data : memref<2xi8> = dense<[3,4]>
        func.func @choose(%test:i1, %x:i8) -> i8 {
            %p = memref.get_global @data : memref<2xi8>
            %i = arith.constant 1 : index
            %v = memref.load %p[%i] : memref<2xi8>
            cf.cond_br %test, ^join(%v:i8), ^join(%x:i8)
        ^join(%t:i8):
            %r = arith.addi %t,%x : i8
            return %r : i8
        }
        """,
        """
        int main(void) {
            assert(choose(1,2) == 6);
            assert(choose(0,2) == 4);
        }
        """,
    )
    assert " ? " in result.source
    assert "(uint8_t)(mlir_arg1)" not in result.source
