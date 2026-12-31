# Compiler contract

`emit(module, *, options=Options(), semantics=None)` accepts a string containing one MLIR module. It
runs LLVM 22's `mlir-opt` for verification and generic printing. The module
declares every global, initializer, function, and external effect. A caller
supplies ordinary definitions for external symbols when linking the C program.

## Supported input

- A flat `builtin.module` containing `func.func` and `memref.global`.
  Use distinct C99 identifiers starting with a letter. Avoid reserved names,
  macros and names declared in the C integer, boolean, limits and size headers.
- Functions take and return scalar integers. Direct calls, recursive calls
  and external declarations are supported. Multiple results share a C struct
  per ordered type tuple. Include the generated header in the calling
  translation unit to obtain the exact prototypes and result types.
- Values use signless `i1`, `i8`, `i16`, `i32`, `i64` and `index`. The C
  representations are `bool`, the corresponding `uintN_t` and `size_t`.
  Use a C target with matching index width, eight-bit bytes and exact-width
  unsigned types. Signed operations interpret operands as two's complement.
- Integer operations include constants, addition, subtraction, multiplication,
  bitwise and/or/xor, shifts, comparisons, min/max, selection, truncation,
  extension and index casts. Arithmetic wraps at the result width. Signed
  shifts and comparisons are implemented with unsigned operations.
- Global memory supports dense static row-major arrays of positive rank,
  `memref.get_global`, `memref.load` and `memref.store`. Each reference must
  resolve to a global. Use explicit loads, shifts and masks for byte ordering.
  Keep indices in range. Constant storage must never be written.
- Control flow uses `cf.br`, `cf.cond_br`, `cf.switch` and `func.return`.
  Edge arguments are assigned in parallel. A cycle needs one saved value.
  Natural loops use structured C, with labels for remaining transfers.
- `ub.poison` integer values are refined to zero and reported in diagnostics.
  Out-of-range shifts use a reduced count. Equivalence applies only to
  executions with defined MLIR behavior. Neither choice validates that
  observable effects are independent of poison.
- Unmodeled operations, properties, calling conventions and attributes are
  outside the input contract. Normalize structured regions and dynamic
  storage before calling the compiler. Unsupported input raises
  `ValueError`. A missing tool raises `FileNotFoundError`.

## Output

`Result.source` is a complete compilation unit. `Result.header` contains
the declarations needed by callers. Compile the implementation separately.
`Result.source_map` maps one-based implementation line numbers to tuples of
opaque MLIR location strings. Inlined operands may contribute more than one
location. Unused operations may have no emitted line. The CLI serializes the
map as JSON, whose keys are strings. `Result.diagnostics` lists refinements.

`Options(structured=False, inline=False)` selects an explicit CFG with
temporaries. The equivalent CLI flag is `--explicit`. Both options control
presentation. Input types, control flow and effects come from MLIR alone.

The module must be trusted. This package invokes a native compiler and
generates code that can invoke declared external functions.

Structured output can factor shared regions into private C functions.
`Result.pieces` maps each affected input function to the names of its
generated helpers. Pass `Options(outline=False)` to keep each input
function together. The source map covers all emitted helpers.

`Options(scalarize=True)` declares rank-one globals with one element as
scalars. This changes their C ABI. Use the same setting for all translation
units that declare or define the same globals. Other arrays keep their shape.

`Options(group_state=True)` puts public writable globals in one
`struct mlir_state mlir_state`. Each original name becomes a member.
Every unit must give the complete list in the same order and use the same
scalarization setting. One unit defines the complete state and all other
units declare it. Private globals and constants retain their own linkage.
The identifiers `mlir_state` and `MLIR_STATE_MEMBERS_DEFINED` are reserved
in this mode.

Use `Options(imported_data=True)` when the translation unit includes
definitions or declarations of every external memref before the generated
code. The caller supplies the same shapes, element types, scalarization
and grouped state layout. The implementation omits redundant data declarations
and keeps forward declarations for calls to later functions. The returned
header still declares public functions.

## Read instrumentation

Use `Options(preserve_loads=True)` to trace reads in generated C.
The expression builder keeps loads in temporaries and outlined functions
receive the values of earlier loads. This includes reads of constant
arrays. Instrument the emitted source before compiling it. The C objects
remain ordinary nonvolatile storage, so a native optimizer can eliminate
unused reads.

## Optional names

Pass a `Semantics` object to annotate a translation without changing its ABI.
For example, `Semantics(addresses={("put", 0): {4096: "PORT"}}, views={("ram", 4): "ticks"})`
names address 4096 for the first argument of `put` and names a view starting at
element four of `ram`. Indices and argument numbers start at zero. The emitter
uses a name for the exact literal or a constant addend of an address. It
keeps byte offsets and integer wrapping. A view of a rank-one array uses
the same storage and only factors out an offset when the addition cannot
wrap. A scalar view names the existing object.

Names must be unique C identifiers that do not clash with the module,
generated identifiers or header macros. Definitions are local to the C
source and removed after the functions. Source maps use the resulting
line numbers. No target register map is built into the compiler.

## Record members

With `Options(group_state=True)`, use
`Semantics(records={"ram": ("rows", ("level", "mode"))})` to lay out
`ram` as `mlir_state.rows`, an array of two-byte records. Supply the
same layout in every translation unit. Each record needs a power-of-two
number of distinct byte fields in storage order. The public writable
global must be a rank-one `i8` array containing a whole number of records.
The generated C checks the stride and byte alignment at compile time.

Constant indices and proven shifted byte selectors become field accesses
such as `mlir_state.rows[i & 127u].mode`. The mask preserves byte overflow
in the original shift. Other indices access the unsigned character
representation of the entire array, sharing the same storage.

## Control flow and local names

Set `Options(shared_only=True)` to limit outlining to shared continuations.
Set `reuse_temporaries=False` to keep unrelated definitions separate, even
when their lifetimes do not overlap. Edge copies may still coalesce.
Independent loads of a named view or field inherit its name. For indexed
address expressions the named base precedes the offset.

## Indexed address constructors

Declare a private external function such as `func.func private @address(i8) -> i16`
and pass `Semantics(indexed={"address": ("FIELD", 0x1234, 3, "slot")})`.
This supplies the pure implementation of the declaration. The C source
defines `FIELD(index)` as `(0x1234u + (index) * 3u)` and calls it as
`FIELD(slot)`. The declaration needs no external definition or prototype.
The base and stride must be nonnegative integers satisfying
`base + 255 * stride <= 65535`. Computed selectors are evaluated once and
narrowed to a byte before substitution. A shared address can appear at
several call sites without repeating effects.

## Parameter and operand names

Use bare function names without `@` and zero-based argument numbers.
`Semantics(parameters={"send": ("slot", "value")})` names all parameters
of `send` and suggests the same names for its callers' operands.
`sinks={("send", 1): "pitch"}` overrides that suggestion for the second
argument. A more specific key such as `("put", 1, "address")` applies
when another operand of `put` is the direct result of the indexed
constructor `address` and no other constructor is present.

Explicit parameter names take priority in the function body. Inferred
names require agreement among uses, including indexed selectors and
loop counters. Roles propagate backwards along branch arguments and
stop at computations and conversions. A shared local inherits a role only
if all values using the local agree. Hints leave inline expressions intact.
When a load
needs its own storage, its proven field or view takes priority over an
inferred parameter name. Explicit sink and selector names take priority
over the load source. Independent values keep distinct names, using numeric
suffixes to avoid collisions with symbols, macros and other locals.
Use valid C identifiers outside the generated name prefix. Metadata for
absent functions is permitted so separate units can share a description.

## Local value roles

Use `Semantics(values={"site:123": "phase"})` to suggest a fallback
name for a result with `loc("site:123"("original"))`. Keys match the
outer named location exactly. Use distinct tags across the module when
results need different roles. The tags survive SSA renumbering and
outlining. The source map retains the complete original location.

Only single-result operations with existing local storage qualify.
An inlined expression stays inline and captured parameters keep their
own names. Shared storage and merged operations require matching roles.
Call operands, proven storage accesses and record indices take precedence.
A stored unit increment or decrement of the same view or field can supply
a name such as `next_timer` for its result. Proven row selectors use
`record_index` when the value has no stronger role.

## Naming across calls

Set `Semantics(flow=Flow(...))` to track roles in a translation unit.
Use `storage` for authoritative global names, `views` for authoritative
view names and `origins` for trusted keys of `Semantics.values`.
For a function writing a value to a fixed destination, use
`outputs={("put", 0, 1): {4096: "level"}}` to name argument one when
argument zero equals 4096. Indexed constructors and `sinks` provide
the corresponding roles for computed destinations and typed helpers.

A load or origin tag supplies a source. A store or output supplies a
destination. Copies, alternatives, private calls and returns carry this
information in the applicable direction. Every incoming alternative
must agree for a source to pass through a merge. A unique source has
priority over a destination. Conflicting outputs supply no name.
Specify `weak={("save", 0)}` to allow stronger evidence to replace
the first parameter hint of `save`. Other explicit parameters keep
their declared names.

Use `joins` to list functions that assemble two bytes in low and high
order into a word. Matching `_lo` and `_hi` names supply the word stem
at each call. In a named update, an addition or subtraction from a value
of that same role identifies an adjustment. Selecting between adding
and subtracting the same operand also distinguishes the base from
the adjustment. These roles affect identifiers only.
