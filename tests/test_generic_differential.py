"""Cross-check C99 against stock MLIR-to-LLVM execution on non-machine workloads."""

import subprocess

import pytest

from deity_informant_emitc import emit, Options

# An insertion sort using nested loops and an early exit from the inner loop.
SORT = """
memref.global "private" @items : memref<6xi32> = dense<[3, -1, 12, -5, 3, 4]>
func.func @compute(%which:i32) -> i32 {
  %a = memref.get_global @items : memref<6xi32>
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %size = arith.constant 6 : index
  cf.br ^outer(%one:index)
^outer(%i:index):
  %key = memref.load %a[%i] : memref<6xi32>
  cf.br ^inner(%i:index)
^inner(%j:index):
  %first = arith.cmpi eq, %j, %zero : index
  cf.cond_br %first, ^insert, ^test
^test:
  %prev = arith.subi %j, %one : index
  %element = memref.load %a[%prev] : memref<6xi32>
  %fits = arith.cmpi sle, %element, %key : i32
  cf.cond_br %fits, ^insert, ^shift
^shift:
  memref.store %element, %a[%j] : memref<6xi32>
  cf.br ^inner(%prev:index)
^insert:
  memref.store %key, %a[%j] : memref<6xi32>
  %next = arith.addi %i, %one : index
  %more = arith.cmpi ult, %next, %size : index
  cf.cond_br %more, ^outer(%next:index), ^done
^done:
  %idx = arith.index_castui %which : i32 to index
  %v = memref.load %a[%idx] : memref<6xi32>
  return %v : i32
}"""

IRREDUCIBLE = """
func.func @compute(%start:i32) -> i32 {
  %one = arith.constant 1 : i32
  %zero = arith.constant 0 : i32
  %low = arith.andi %start,%one : i32
  %odd = arith.cmpi ne,%low,%zero : i32
  cf.cond_br %odd, ^a(%start:i32), ^b(%start:i32)
^a(%x:i32):
  %p = arith.subi %x,%one : i32
  %stop = arith.cmpi eq,%x,%zero : i32
  cf.cond_br %stop, ^end(%one:i32), ^b(%p:i32)
^b(%y:i32):
  %q = arith.subi %y,%one : i32
  %finish = arith.cmpi eq,%y,%zero : i32
  cf.cond_br %finish, ^end(%zero:i32), ^a(%q:i32)
^end(%r:i32):
  return %r : i32
}"""

ARITHMETIC = """
func.func @compute(%i:i32) -> i32 {
    %x = arith.trunci %i : i32 to i16
    %bias = arith.constant -3 : i16
    %delta = arith.addi %x, %bias : i16
    %high = arith.constant -32768 : i16
    %wide = arith.ori %delta, %high : i16
    %square = arith.muli %wide, %wide : i16
    %shift = arith.shli %square, %x : i16
    %flip = arith.cmpi ult, %delta, %x : i16
    %pick = arith.select %flip, %shift, %delta : i16
    %val = arith.shrsi %pick, %x : i16
    %r = arith.extsi %val : i16 to i32
    return %r : i32
}
"""

DRIVER = """
#include <stdio.h>
#include <stdint.h>
extern uint32_t compute(uint32_t);
int main(void) {
  for (unsigned i=0; i<6; ++i)
    printf("%u\\n", (unsigned)compute(i));
}
"""


def _run(args, text=None):
    return subprocess.run(
        args, input=text, check=True, capture_output=True, text=True, timeout=20
    ).stdout


@pytest.mark.parametrize("program", [SORT, IRREDUCIBLE, ARITHMETIC])
def test_differential(tmp_path, program):
    lowered = _run(["mlir-opt", "--convert-to-llvm", "--reconcile-unrealized-casts"], program)
    llvm = _run(["mlir-translate", "--mlir-to-llvmir"], lowered)
    driver = tmp_path / "driver.c"
    driver.write_text(DRIVER)
    executable = tmp_path / "run"
    _run(["clang-22", "-O2", str(driver), "-x", "ir", "-", "-o", str(executable)], llvm)
    reference = _run([str(executable)])
    for mode in (True, False):
        c = emit(program, options=Options(structured=mode, inline=mode))
        _run(
            [
                "gcc",
                "-std=c99",
                "-pedantic-errors",
                "-O2",
                str(driver),
                "-x",
                "c",
                "-",
                "-o",
                str(executable),
            ],
            c.source,
        )
        assert _run([str(executable)]) == reference
