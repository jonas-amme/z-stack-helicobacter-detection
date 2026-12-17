"""Tune the image-level NMS threshold and the detection threshold of a trained model on the validation set.

Runs inference once with the image-level NMS disabled, then sweeps the NMS threshold and, for each
value, the detection threshold, keeping the pair with the best pooled F1. The result is written back to
the model YAML (``nms_thresh``, ``det_thresh``). ``train.py`` and ``distill.py`` do this automatically.

Example:
    python optimize_nms.py --config_file models/a4_0/ZStackFCOS_a4_0.yaml \\
        --dataset <data>/annotations/val.json --img_dir <data>
"""
import argparse

from helicobacter.optimize import DET_MIN, IMAGE_NMS_GRID, optimize_nms


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config_file",    type=str, required=True, help="Model YAML (updated in place unless --output_file).")
    parser.add_argument("--dataset",        type=str, required=True, help="Validation annotation JSON.")
    parser.add_argument("--img_dir",        type=str, required=True, help="Folder with the ROI OME-TIFFs and manifest.csv.")
    parser.add_argument("--mode",           type=str, default=None, choices=['2d', '3d'], help="Default: by model.")
    parser.add_argument("--z_range",        nargs=2, type=int, default=None, metavar=("START", "END"), help="Planes START..END-1. Default: the model's own window centred on --default_frame.")
    parser.add_argument("--default_frame",  type=int, default=16, help="Centre plane for the default --z_range.")
    parser.add_argument("--det_min",        type=float, default=DET_MIN, help="Score floor for collection and the det_thresh sweep.")
    parser.add_argument("--image_nms_grid", nargs=3, type=float, default=IMAGE_NMS_GRID, metavar=("MIN", "MAX", "STEP"), help="Image-level NMS IoU sweep (inclusive).")
    parser.add_argument("--batch_size",     type=int, default=8)
    parser.add_argument("--device",         type=str, default='cuda')
    parser.add_argument("--num_workers",    type=int, default=0)
    parser.add_argument("--overlap",        type=float, default=0.3, help="Overlap between patches.")
    parser.add_argument("--box_format",     type=str, default='xyxy')
    parser.add_argument("--preds_file",     type=str, default=None, help="Cache of the pre-image-NMS predictions (.pkl); reused if it exists.")
    parser.add_argument("--overwrite",      action="store_true", help="Recompute the predictions even if the cache exists.")
    parser.add_argument("--output_file",    type=str, default=None, help="Write the updated config here instead of overwriting --config_file.")
    return parser.parse_args()


if __name__ == "__main__":
    optimize_nms(**vars(get_args()))
    print('End of script.')
