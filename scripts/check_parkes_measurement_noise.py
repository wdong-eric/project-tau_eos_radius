"""Map Parkes TNECORR declarations onto a prepared psrspin Feather file.

Print source line numbers, selector flags, selector values, and unchanged
amplitude tokens, followed by exact flag-match counts and selection overlaps.
These overlaps describe selected TOAs, not shared jitter epochs. This
diagnostic does not construct epochs or validate a measurement covariance.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parfile", type=Path, help="Parkes parameter file")
    parser.add_argument("feather", type=Path, help="Existing psrspin Feather export")
    args = parser.parse_args(argv)

    declarations: list[tuple[int, str, str, str]] = []
    for line_number, line in enumerate(args.parfile.read_text().splitlines(), start=1):
        fields = line.split()
        if fields and fields[0] == "TNECORR":
            if len(fields) != 4:
                raise ValueError(
                    f"{args.parfile}:{line_number}: expected "
                    "TNECORR -flag value amplitude"
                )
            _, selector, value, declared_amplitude = fields
            if not selector.startswith("-") or len(selector) == 1:
                raise ValueError(
                    f"{args.parfile}:{line_number}: expected a nonempty "
                    f"selector flag prefixed by '-', got {selector!r}"
                )
            declarations.append(
                (line_number, selector.removeprefix("-"), value, declared_amplitude)
            )

    if not declarations:
        raise ValueError(f"{args.parfile}: no TNECORR declarations found")

    import numpy as np

    from psrspin.observations import SpinPulsar

    psr = SpinPulsar.from_feather(args.feather)
    # Use all preserved flags: a row may match several independent declarations.
    masks = np.stack(
        [psr.pulsar.flags[flag] == value for _, flag, value, _ in declarations]
    )

    print(f"Pulsar: {psr.pulsar.name}")
    print(f"Prepared TOAs: {psr.n_rows}")
    print("line\tflag\tvalue\tdeclared_amplitude")
    for declaration in declarations:
        print(*declaration, sep="\t")
    print(f"Total TNECORR declarations: {len(declarations)}")
    counts = Counter(flag for _, flag, _, _ in declarations)
    print("Declarations by flag:", ", ".join(f"{flag}={n}" for flag, n in counts.items()))

    print("Flag availability (null and empty values remain distinct):")
    print("flag\tnull_rows\tempty_rows")
    for flag in counts:
        values = psr.pulsar.flags[flag]
        print(
            flag,
            sum(value is None for value in values),
            np.count_nonzero(values == ""),
            sep="\t",
        )

    print("Selected TOAs per declaration:")
    print("line\tselected_rows")
    for declaration, selected in zip(declarations, masks, strict=True):
        print(declaration[0], np.count_nonzero(selected), sep="\t")

    print("Declarations matched per TOA:")
    print("matched_declarations\trows")
    matches, row_counts = np.unique(masks.sum(axis=0), return_counts=True)
    for matched, count in zip(matches, row_counts, strict=True):
        print(matched, count, sep="\t")

    print("Nonzero pairwise selection overlaps (par-file line numbers):")
    print("line_a\tline_b\tshared_rows")
    for left in range(len(declarations)):
        for right in range(left + 1, len(declarations)):
            shared = np.count_nonzero(masks[left] & masks[right])
            if shared:
                print(declarations[left][0], declarations[right][0], shared, sep="\t")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
