"""Run a trained model on an annotation set and save the raw predictions (no metrics).

The predictions are written as a pickle ``{file_name: {'boxes', 'scores', 'labels'}}`` with boxes
in the slide frame of the annotation file. No detection threshold is applied beyond the one in the
config unless ``--det_thresh`` is given (use ``--det_thresh 0.05`` to keep low-confidence boxes).

Example:
    python inference.py --config_file models/a4_0/ZStackFCOS_a4_0.yaml \\
        --dataset_file <data>/annotations/test.json --img_dir <data> --preds_file preds/a4_0_test.pkl
"""
import argparse
import pickle
from pathlib import Path

from helicobacter.dataset import read_json_data
from helicobacter.inference import (
    PatchInference, default_mode, default_z_range, load_model_from_config, predict_images)


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config_file",    type=str, required=True, help="Model YAML written by train.py.")
    parser.add_argument("--dataset_file",   type=str, required=True, help="Annotation JSON that defines the images / regions to process.")
    parser.add_argument("--img_dir",        type=str, required=True, help="Folder with the ROI OME-TIFFs and manifest.csv.")
    parser.add_argument("--preds_file",     type=str, required=True, help="Where to save the predictions (.pkl).")
    parser.add_argument("--mode",           type=str, default=None, choices=['2d', '3d'], help="3d: one pass over the z-window. 2d: per plane, then merged. Default: by model.")
    parser.add_argument("--z_range",        nargs=2, type=int, default=None, metavar=("START", "END"), help="Planes START..END-1. Default: the model's own window centred on --default_frame.")
    parser.add_argument("--default_frame",  type=int, default=16, help="Centre plane for the default --z_range.")
    parser.add_argument("--nms_thresh",     type=float, default=None, help="Image-level NMS threshold. Default: nms_thresh of the config.")
    parser.add_argument("--det_thresh",     type=float, default=None, help="Score threshold. Default: det_thresh of the config.")
    parser.add_argument("--batch_size",     type=int, default=8)
    parser.add_argument("--device",         type=str, default='cuda')
    parser.add_argument("--num_workers",    type=int, default=0)
    parser.add_argument("--overlap",        type=float, default=0.3, help="Overlap between patches.")
    parser.add_argument("--box_format",     type=str, default='xyxy')
    return parser.parse_args()


def main(args):
    for path, what in ((args.config_file, 'config_file'), (args.dataset_file, 'dataset')):
        if not Path(path).exists():
            raise FileNotFoundError(f"Could not find {what}: {path}")
    if not Path(args.img_dir).is_dir():
        raise ValueError(f"This is not a directory: {args.img_dir}")

    dataset = read_json_data(args.dataset_file, args.box_format)
    model, config = load_model_from_config(args.config_file, det_thresh=args.det_thresh)
    mode = args.mode or default_mode(config)
    z_range = tuple(args.z_range) if args.z_range else default_z_range(config, args.default_frame, mode)

    processor = PatchInference(
        model, mode=mode, z_range=z_range, batch_size=args.batch_size, num_workers=args.num_workers,
        nms_thresh=config.nms_thresh if args.nms_thresh is None else args.nms_thresh, device=args.device)
    preds = predict_images(processor, dataset, args.img_dir, config.patch_size, args.overlap)

    preds_file = Path(args.preds_file)
    preds_file.parent.mkdir(parents=True, exist_ok=True)
    with open(preds_file, 'wb') as file:
        pickle.dump(preds, file)
    print(f"Saved predictions of {len(preds)} images to {preds_file}")


if __name__ == "__main__":
    main(get_args())
