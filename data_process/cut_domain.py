"""Extract original, unfitted DateDB domain PDBs from local mmCIF structures.

CATH start-end:chain and SCOPe chain:start-end use author residue numbers.
The supplementary CATH chain:start-end records use mmCIF label_seq_id.
All chain IDs are author IDs and are case sensitive. Only the first model
is used. Comma-separated segments follow the order in the DateDB list.
"""

import argparse
import gzip
import io
import re
import sys
from collections import defaultdict
from pathlib import Path

from Bio.PDB import PDBIO, FastMMCIFParser, Select
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.PDBExceptions import PDBConstructionException, PDBException, PDBIOException

PDB_ERRORS = (
    OSError,
    ValueError,
    KeyError,
    IndexError,
    PDBException,
    PDBConstructionException,
    PDBIOException,
)


def read_domains(path, ids=None):
    """Group requests by source structure, keeping DateDB IDs intact."""
    groups = defaultdict(list)
    wanted = set(ids or ())
    seen = set()
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 4 or fields[0] not in ("CATH", "SCOPe"):
            raise ValueError(f"{path} line {number} requires a DateDB entry")
        database, key, _, regions = fields
        if wanted and key not in wanted:
            continue
        match = re.fullmatch(r"([a-zA-Z0-9]{4})_([a-zA-Z0-9])_\d+", key)
        if not match or key in seen:
            raise ValueError(f"{path} line {number} has an invalid or duplicate ID {key}")
        pdb, chain = match.groups()
        groups[pdb].append((key, database, chain, regions))
        seen.add(key)
    if wanted - seen:
        raise ValueError(f"Unknown DateDB IDs {sorted(wanted - seen)}")
    if not seen:
        raise ValueError(f"No entries in {path}")
    return groups


def intervals(database, chain, regions):
    """Return (author chain, use label_seq_id, start, end) for each segment."""
    result = []
    for piece in regions.split(","):
        left, sep, right = piece.partition(":")
        if not sep:
            raise ValueError(f"Missing chain in {piece}")
        if re.fullmatch(r"[A-Za-z0-9]", left):
            name, bounds = left, right
            by_label = database == "CATH"
        else:
            name, bounds = right, left
            by_label = False
        if not re.fullmatch(r"[A-Za-z0-9]", name) or (not result and name != chain):
            raise ValueError(f"Chain mismatch in {piece} for {chain}")
        if not bounds:
            start = end = None
        else:
            match = re.fullmatch(r"(-?\d+)-(-?\d+)", bounds)
            if not match:
                raise ValueError(f"Unsupported range or insertion code in {piece}")
            start, end = map(int, match.groups())
            if start > end:
                raise ValueError(f"Reversed interval {piece} requires manual validation")
        result.append((name, by_label, start, end))
    return result


def locate(directory, pdb):
    for parent in (directory, directory / pdb[1:3].lower(), directory / pdb[-2:].lower()):
        for stem in (pdb.lower(), pdb.upper()):
            for suffix in (".cif", ".cif.gz", ".mmcif", ".mmcif.gz"):
                path = parent / (stem + suffix)
                if path.is_file():
                    return path
    raise FileNotFoundError(f"Missing {pdb}.cif under {directory}")


def sequence_numbers(handle):
    """Map author chain and residue numbers to sequence positions for CATH."""
    handle.seek(0)
    cif = MMCIF2Dict(handle)
    result = {}
    names = ("group_PDB", "auth_asym_id", "auth_seq_id", "pdbx_PDB_ins_code", "label_seq_id")
    for group, chain, author, ins, seq in zip(*(cif["_atom_site." + s] for s in names)):
        if group != "ATOM" or seq in ("?", "."):
            continue
        key = (chain, int(author), " " if ins in (".", "?") else ins)
        if result.setdefault(key, int(seq)) != int(seq):
            raise ValueError(f"Ambiguous label_seq_id for {key}")
    return result


class OneChain(Select):
    def __init__(self, chain):
        self.chain = chain

    def accept_model(self, model):
        return model.id == 0

    def accept_chain(self, chain):
        return chain.id == self.chain


def chain_lines(writer, name):
    """Keep chain-local atom serials even for discontinuous domains."""
    stream = io.StringIO()
    writer.save(stream, OneChain(name))
    return [
        line for line in stream.getvalue().splitlines() if line.startswith(("ATOM  ", "HETATM"))
    ]


def extract(writer, parts, seq):
    """Select inclusive intervals without inventing missing residues or duplicating atoms."""
    chains = {}
    selected = defaultdict(list)
    for chain, by_label, low, high in parts:
        if chain not in chains:
            chains[chain] = chain_lines(writer, chain)
        keep = set()
        for i, line in enumerate(chains[chain]):
            number, ins = int(line[22:26]), line[26]
            if low is not None:
                if by_label:
                    position = seq.get((chain, number, ins))
                    if position is None or line.startswith("HETATM"):
                        continue
                else:
                    if number in (low, high) and ins != " ":
                        raise ValueError(f"Ambiguous insertion at boundary {chain} {number}{ins}")
                    position = number
                if not low <= position <= high:
                    continue
            keep.add(i)
        if not any(chains[chain][i].startswith("ATOM  ") for i in keep):
            raise ValueError(f"No ATOM coordinates for {chain} {low} to {high}")
        if keep.intersection(selected[chain]):
            raise ValueError(f"Overlapping segments on chain {chain} require manual validation")
        selected[chain].extend(sorted(keep))

    output = []
    for chain, records in chains.items():
        for i in selected[chain]:
            line = records[i]
            if len(chains) > 1:
                if len(output) >= 99998:
                    raise ValueError("Multi-chain record exceeds PDB serial range")
                line = f"{line[:6]}{len(output) + 1:5d}{line[11:]}"
            output.append(line)
        last = output[-1]
        output.append(f"TER   {int(last[6:11]) + 1:5d}      {last[17:27]}")
    return "\n".join(output + ["END", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("list_file", type=Path, help="One CATH or SCOPe DateDB list")
    parser.add_argument("--cif-dir", type=Path, required=True, help="Local mmCIF directory")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Separate directory per DateDB"
    )
    parser.add_argument("--ids", nargs="+", help="Only extract these structure IDs")
    args = parser.parse_args()
    groups = read_domains(args.list_file, args.ids)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    errors = written = 0
    for pdb, requests in groups.items():
        try:
            path = locate(args.cif_dir, pdb)
            with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as handle:
                model = FastMMCIFParser(QUIET=True).get_structure(pdb, handle)
                seq = (
                    sequence_numbers(handle)
                    if any(
                        db == "CATH" and region.startswith(chain + ":")
                        for _, db, chain, region in requests
                    )
                    else {}
                )
            writer = PDBIO()
            writer.set_structure(model)
        except PDB_ERRORS as error:
            print(f"{pdb} ({len(requests)} domains) - {error}", file=sys.stderr)
            errors += len(requests)
            continue
        for key, database, chain, region in requests:
            try:
                segments = intervals(database, chain, region)
                data = extract(writer, segments, seq)
                target = args.output_dir / (key + ".pdb")
                # Exclusive creation catches case-only ID collisions as well.
                with target.open("x") as output:
                    output.write(data)
                written += 1
            except PDB_ERRORS as error:
                print(f"{key} {region} - {error}", file=sys.stderr)
                errors += 1
    print(f"Extracted {written} domains, {errors} errors")
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
