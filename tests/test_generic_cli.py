"""Public interface and unsupported input diagnostics."""

from io import StringIO
import json
import sys

import pytest

from deity_informant_emitc import emit
from deity_informant_emitc.__main__ import main

IDENTITY = 'func.func @identity(%x:i64) -> i64 {return %x : i64 loc("identity")}'


def test_file(tmp_path):
    module = tmp_path / "input.mlir"
    module.write_text(IDENTITY)
    output, header, origins = (tmp_path / name for name in ["out.c", "out.h", "out.json"])
    main(list(map(str, [module, "-o", output, "--header", header, "--source-map", origins])))
    assert "uint64_t identity(uint64_t);" in header.read_text()
    lines = output.read_text().splitlines()
    locations = json.loads(origins.read_text())
    assert any(
        "return " in lines[int(n) - 1] for n, values in locations.items() if '"identity"' in values
    )


def test_stdio(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", StringIO(IDENTITY))
    main(["-", "--explicit"])
    assert capsys.readouterr().out == emit(IDENTITY).source
    monkeypatch.setattr(sys, "stdin", StringIO("invalid"))
    with pytest.raises(SystemExit) as error:
        main(["-"])
    assert error.value.code == 2
