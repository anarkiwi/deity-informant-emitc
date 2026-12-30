# deity-informant-emitc

Compile integer MLIR with explicit control flow to C99. Python 3.12 or later on Linux and LLVM 22's `mlir-opt` on PATH are required.

```sh
pip install deity-informant-emitc
deity-informant-emitc input.mlir -o generated.c --header generated.h --source-map lines.json
```

```python
from deity_informant_emitc import emit

result = emit("func.func @identity(%x: i32) -> i32 { return %x : i32 }")
print(result.source)
```

See [input and output contracts](docs/semantics.md) and [development](docs/development.md).
