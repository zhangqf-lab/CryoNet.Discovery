"""Generate a ChimeraX shell script to prepare the 5 Å benchmark domain maps.

Use one six-column test list and a separate output directory per database.
The reference domain PDBs define benchmark inputs from whole maps only.
This is unrelated to intensity clipping or a 3-sigma crop during inference.
Skip this step for prepared maps.
"""

import argparse
import re
import shlex
from pathlib import Path


def quoted(path):
    """Quote for the ChimeraX command parser, before shell quoting."""
    if any(char in str(path) for char in '";\r\n'):
        raise ValueError(f"Unsupported character in path {path!r}")
    return f'"{path}"'


def commands(args):
    seen = set()
    for number, line in enumerate(args.list_file.read_text().splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 6 or fields[0] not in ("CATH", "SCOPe"):
            raise ValueError(f"Expected six-column benchmark data at line {number}")
        _, domain, _, _, emdb, _ = fields
        match = re.fullmatch(r"[A-Za-z0-9]{4}_([A-Za-z0-9]_\d+)", domain)
        if not match or not re.fullmatch(r"\d+", emdb):
            raise ValueError(f"Invalid domain or EMDB identifier at line {number}")
        source = args.map_dir / f"{emdb}.map"
        model = args.pdb_dir / f"{domain}.pdb"
        target = args.output_dir / f"{args.prefix}{emdb}_{match[1]}.map"
        if target in seen:
            raise ValueError(f"Duplicate output {target}")
        seen.add(target)
        # Keep the original display step. Zone uses the full-resolution source.
        cmd = (
            f"open {quoted(source)}; volume #1 region all step 64; open {quoted(model)}; "
            "volume zone #1 nearAtoms #2 range 5 newMap true minimalBounds true; "
            f"save {quoted(target)} #3; close #2,3; exit"
        )
        out = shlex.quote(str(target))
        yield (
            f"if [ ! -s {out} ]; then\n"
            f"  {shlex.quote(args.chimerax)} --nogui --cmd {shlex.quote(cmd)}\n"
            f"  test -s {out}\nfi\n"
        )
    if not seen:
        raise ValueError("Empty test list")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("list_file", type=Path, help="One six-column CATH or SCOPe test list")
    parser.add_argument("--map-dir", type=Path, required=True, help="Whole <EMDB>.map files")
    parser.add_argument("--pdb-dir", type=Path, required=True, help="Reference <domain>.pdb files")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Destination for domain maps"
    )
    parser.add_argument("--script", type=Path, default=Path("chimerax_cut.sh"))
    parser.add_argument("--chimerax", default="chimerax", help="ChimeraX executable")
    parser.add_argument("--prefix", default="emd_5r_chimera_", help="Use '' for unprefixed names")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]*", args.prefix):
        parser.error("Invalid filename prefix")
    for field in ("map_dir", "pdb_dir", "output_dir"):
        setattr(args, field, getattr(args, field).resolve())
    jobs = list(commands(args))
    with args.script.open("x") as stream:
        stream.write(f"#!/bin/sh\nset -eu\nmkdir -p {shlex.quote(str(args.output_dir))}\n")
        stream.writelines(jobs)
    print(f"Wrote {len(jobs)} commands. Run sh {shlex.quote(str(args.script))}")


if __name__ == "__main__":
    main()
