"""Export a StreamSim neural surrogate ensemble (hsml) to a non-pickle NumPy archive for StreamJAX."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from hsml.params import moisture_metadata


def export(directory, destination):
    """Write named parameters, normalization and stacked CPU ensemble weights."""
    directory = Path(directory)
    metadata = moisture_metadata(json.loads((directory / "surrogate.json").read_text(encoding="utf-8")))
    checkpoint = torch.load(directory / "surrogate.pt", map_location="cpu", weights_only=True)
    inputs, outputs, width, depth = checkpoint["shape"]
    states = checkpoint["states"]
    if not states or len(states) != metadata["members"]:
        raise ValueError("checkpoint and metadata disagree on ensemble size")
    names = metadata["param_names"]
    params = {p["name"]: p for p in metadata["params"]}
    if inputs != len(names) or outputs != len(metadata["names"]):
        raise ValueError("checkpoint dimensions do not match named quantities")

    def stack(key):
        """Keep ensemble member as the first axis for each tensor."""
        return np.stack([s[key].detach().numpy() for s in states])

    arrays = dict(format=np.asarray("streamjax.hsml.v1"), parameter_names=names,
                  observation_names=metadata["names"], units=[params[n]["unit"] for n in names],
                  lower=[params[n]["lo"] for n in names], upper=[params[n]["hi"] for n in names],
                  logarithmic=[params[n]["log"] for n in names], depth=depth, skip=stack("skip.weight"),
                  y_mean=checkpoint["y_mean"].detach().numpy(), y_std=checkpoint["y_std"].detach().numpy())
    for i in range(depth+1):
        arrays[f"weight_{i}"] = stack(f"mlp.{2*i}.weight")
        arrays[f"bias_{i}"] = stack(f"mlp.{2*i}.bias")
    # File handle preserves an explicitly supplied path and prevents an implicit .npz suffix.
    with Path(destination).open("wb") as output:
        np.savez_compressed(output, **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="hsml directory containing surrogate.pt and surrogate.json")
    parser.add_argument("destination", type=Path, help="output NumPy archive (.npz)")
    args = parser.parse_args()
    export(args.directory, args.destination)
