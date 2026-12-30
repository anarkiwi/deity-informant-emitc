"""Compile a standard integer MLIR module to C99."""

import argparse
import json
from pathlib import Path
import sys

from . import emit, Options


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="MLIR file, or - for stdin")
    parser.add_argument("-o", "--output", type=Path, help="C implementation (default stdout)")
    parser.add_argument("--header", type=Path)
    parser.add_argument("--source-map", type=Path)
    parser.add_argument(
        "--explicit", action="store_true", help="use explicit branches and scalar temporaries"
    )
    args = parser.parse_args(argv)
    options = Options(structured=not args.explicit, inline=not args.explicit)
    try:
        source = (
            sys.stdin.read() if args.input == "-" else Path(args.input).read_text(encoding="utf-8")
        )
        result = emit(source, options=options)
        if args.output:
            args.output.write_text(result.source, encoding="utf-8")
        else:
            sys.stdout.write(result.source)
        if args.header:
            args.header.write_text(result.header, encoding="utf-8")
        if args.source_map:
            args.source_map.write_text(json.dumps(result.source_map) + "\n", encoding="utf-8")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for message in result.diagnostics:
        print(message, file=sys.stderr)


if __name__ == "__main__":
    main()
