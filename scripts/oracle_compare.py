#!/usr/bin/env python3
"""Compare two qx-oracle-v1 manifests from the same case."""

import argparse
import json
from pathlib import Path


def load_manifest(directory):
    with (directory / "manifest.json").open(encoding="utf-8") as source:
        manifest = json.load(source)
    if manifest.get("format") != "qx-oracle-v1":
        raise ValueError(f"{directory}: expected qx-oracle-v1")
    return manifest


def tensor_index(directory, tensors):
    index = {}
    for tensor in tensors:
        key = tensor["step"], tensor["seq"]
        if key in index:
            raise ValueError(f"{directory}: duplicate step/seq {key}")
        index[key] = tensor
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    args = parser.parse_args()

    try:
        a = load_manifest(args.a)
        b = load_manifest(args.b)
        left = tensor_index(args.a, a.pop("tensors"))
        right = tensor_index(args.b, b.pop("tensors"))
    except (OSError, ValueError, KeyError) as err:
        parser.exit(2, f"{err}\n")

    metadata = sorted(key for key in a.keys() | b.keys()
                      if key not in {"args", "created_utc"} and a.get(key) != b.get(key))
    if metadata:
        print("Different case metadata:", ", ".join(metadata))

    matched = mismatched = 0
    for step, seq in sorted(left.keys() | right.keys()):
        lhs, rhs = left.get((step, seq)), right.get((step, seq))
        if lhs == rhs:
            matched += 1
            continue
        mismatched += 1
        if mismatched <= 10:
            if lhs is None or rhs is None:
                present = lhs or rhs
                print(f"step {step} seq {seq}: {present['name']} only in {'A' if lhs else 'B'}")
            else:
                fields = [key for key in lhs.keys() | rhs.keys() if lhs.get(key) != rhs.get(key)]
                print(f"step {step} seq {seq}: {lhs['name']} ({lhs['op']}), "
                      f"{lhs['fnv1a64']} vs {rhs['fnv1a64']}, differs in {', '.join(sorted(fields))}")

    print(f"Matched: {matched}, mismatched: {mismatched}")
    return int(bool(mismatched or metadata))


if __name__ == "__main__":
    raise SystemExit(main())
