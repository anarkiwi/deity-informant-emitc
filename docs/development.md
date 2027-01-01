# Development

Use Linux with Python 3.12 or later, GCC with UBSan, Clang 22, LLVM 22,
`irbridge-read`, `mlir-opt` and `mlir-translate` on PATH. The Dockerfile builds the distribution
and runs the tests against the installed wheel.

```sh
python -m pip install -e '.[dev]'
black --check deity_informant_emitc tests
pylint deity_informant_emitc tests
pysayme check --behaviour
pytest tests/ -n auto --dist=worksteal --cov=deity_informant_emitc --cov-fail-under=86
```

The differential tests compare C99 with an independent lowering through
LLVM. Include an executable case for each change to integer semantics,
memory effects or control flow. Keep examples self-contained and synthetic.

Publish a release tagged `v` followed by the distribution version. The
`publish.yml` workflow runs CI, checks the tag against the installed wheel
and publishes the tested distributions using trusted publishing.
