# Development

Use Linux with Python 3.12 or later, GCC with UBSan, Clang 22, LLVM 22,
`irbridge-read`, `mlir-opt` and `mlir-translate` on PATH. The Dockerfile builds the distribution
and runs the tests against the installed wheel.

```sh
python -m pip install -e '.[dev]'
black --check deity_informant_emitc tests tools
pylint deity_informant_emitc tests tools
lint-imports
deptry deity_informant_emitc
git ls-files | python tools/manifests.py
pysayme check --behaviour
pytest tests/ -n auto --dist=worksteal --cov=deity_informant_emitc --cov-fail-under=86
```

`lint-imports` keeps the package from importing a CPU, the lifter or an analysis.
`deptry` compares imports with declared dependencies. `tools/manifests.py` rejects
exact pins on family packages and manifests without a Dependabot entry. The Docker
build also imports every module from a wheel installed without extras.

The differential tests compare C99 with an independent lowering through
LLVM. Include an executable case for each change to integer semantics,
memory effects or control flow. Keep examples self-contained and synthetic.

Publish a release tagged `v` followed by the distribution version. The
`publish.yml` workflow runs CI, checks the tag against the installed wheel
and publishes the tested distributions using trusted publishing.
