#!/usr/bin/env python3
"""
exportResults2pickle.py

Convert a mixed PyTorch/Python pickle into a CPU-only, plain-Python pickle.

- If input is a Python pickle: uses pickle.load
- Otherwise tries torch.load with map_location=cpu
- Optionally convert torch.Tensor -> numpy.ndarray
"""
import argparse
import pickle
from pathlib import Path

import torch


def parse_args():
    p = argparse.ArgumentParser(
        description="Export a .pkl (PyTorch or Python) to a CPU-only, Python pickle."
    )
    p.add_argument("-i", "--input",  type=Path, required=True,
                   help="Path to input .pkl (either Python or torch-saved).")
    p.add_argument("-o", "--output", type=Path, required=True,
                   help="Where to write the CPU-only pickle.")
    p.add_argument("--to-numpy", action="store_true",
                   help="Convert any torch.Tensor in the data structure to numpy arrays.")
    return p.parse_args()


def load_any_pickle(path: Path):
    """
    Try plain pickle.load; if that fails, fall back to torch.load(map_location=cpu).
    """
    data = None
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
        print(f"→ Loaded with standard pickle ({path.name})")
    except Exception as e:
        print(f"  not a pure-Python pickle ({e}); trying torch.load()...")
        # torch.load accepts a filename or file-like, here we pass the str path
        data = torch.load(str(path), map_location="cpu", weights_only=False)
        print(f"→ Loaded with torch.load ({path.name})")
    return data


def tensor_to_numpy(obj):
    """
    Recursively convert torch.Tensor to numpy.ndarray
    """
    if isinstance(obj, dict):
        return {k: tensor_to_numpy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [tensor_to_numpy(x) for x in obj]
    # PyTorch Tensor guard:
    if hasattr(obj, "cpu") and hasattr(obj, "numpy"):
        return obj.cpu().numpy()
    return obj


def save_python_pickle(data, path: Path):
    """
    Save data with pickle.dump (highest protocol).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"→ Saved CPU pickle to {path}")


def main():
    args = parse_args()

    print(f"Loading input pickle from: {args.input}")
    data = load_any_pickle(args.input)

    if args.to_numpy:
        print("Converting torch.Tensor to numpy.ndarray...")
        data = tensor_to_numpy(data)

    print(f"Writing out CPU-based pickle to: {args.output}")
    save_python_pickle(data, args.output)
    print("Done.")


if __name__ == "__main__":
    main()

'''
infos
python exportResults2pickle.py -i "/workspace/Datasets/pandaset/infos/pandaset_infos_val.pkl"  -o "/workspace/Datasets/pandaset/infos/cpu_pandaset_infos_val.pkl" --to-numpy


resulst>
python exportResults2pickle.py -i "/workspace/OpenPCDet/output/tools/cfgs/pandaset_models/pointpillar/default/eval/epoch_80/val/default/result.pkl" -o "/workspace/OpenPCDet/output/tools/cfgs/pandaset_models/pointpillar/default/eval/epoch_80/val/default/resultCPU.pkl" --to-numpy
'''