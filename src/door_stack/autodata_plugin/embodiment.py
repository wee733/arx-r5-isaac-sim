"""Bind an official AutoData embodiment descriptor to the assembled arm installation."""

import argparse
from pathlib import Path

import yaml


def descriptor(template, bindings):
    document = yaml.safe_load(Path(template).read_text())
    frame = document["reference_frame"]
    frame["body_name"] = bindings[frame["asset_name"]]["bodies"]["arm_mount"]
    return document


def main():
    """Materialize a standard YAML for the official generator's --embodiment option."""
    from door_stack.sim.workcell_manifest import load_asset_manifest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    workcell = load_asset_manifest(args.manifest)
    document = descriptor(args.template, workcell["bindings"])
    args.output.write_text(yaml.safe_dump(document, sort_keys=False))


if __name__ == "__main__":
    main()
