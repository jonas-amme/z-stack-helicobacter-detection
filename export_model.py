"""Package a trained model as a small, portable folder: weights-only checkpoint + YAML.

Training checkpoints carry optimizer state and an absolute path in the YAML. This writes
``<out_dir>/<name>.ckpt`` (just the weights) and ``<out_dir>/<Detector>_<name>.yaml`` whose
``checkpoint`` entry is relative, after checking that the weights fit the architecture. The folder
can be moved, shared or archived as a unit and used directly as ``--config_file``.

Example:
    python export_model.py --config_file experiments/a4_0/ZStackFCOS_a4_0.yaml --out_dir models/a4_0
"""
import argparse
from pathlib import Path

import torch

from helicobacter.factory import ConfigCreator, ModelFactory, load_state_dict_file


def export_model(config_file: str | Path, out_dir: str | Path, name: str = None, verify: bool = True) -> Path:
    config = ConfigCreator.load(config_file)
    name = name or config.model_name
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if verify:
        ModelFactory.load(config)    # raises if the weights do not match the architecture

    ckpt_path = out_dir / f'{name}.ckpt'
    torch.save({'state_dict': load_state_dict_file(config.checkpoint_path())}, ckpt_path)

    config.checkpoint = ckpt_path.name
    config.model_name = name
    yaml_path = out_dir / f'{config.detector}_{name}.yaml'
    config.save(yaml_path)
    print(f'{config.detector} {name}: {ckpt_path.stat().st_size / 1e6:.1f} MB -> {out_dir}')
    return yaml_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config_file", type=str, required=True, help="Model YAML written by train.py.")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--name", type=str, default=None, help="File stem of the exported model (default: model_name).")
    parser.add_argument("--no_verify", dest='verify', action='store_false', help="Skip building the model to check the weights.")
    args = parser.parse_args()
    export_model(args.config_file, args.out_dir, args.name, args.verify)
