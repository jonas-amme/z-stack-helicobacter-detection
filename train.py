"""Train a detector on the z-stack data and tune its thresholds on the validation set.

Models: ``ZStackFCOS``, ``ZStackRTDETR`` (z-stack input) and ``FCOS`` (single-plane 2D baseline).

After training, ``<exp_dir>/<run_name>/<Model>_<run_name>.yaml`` is written (model + checkpoint
description) and ``optimize_nms`` tunes the image-level ``nms_thresh`` and ``det_thresh`` on the
validation set. The YAML is all that ``evaluate.py`` / ``inference.py`` / ``distill.py`` need.

Example (ZStackFCOS with cross-attention fusion over 7 planes, as in the paper):

    python train.py --model ZStackFCOS --run_name a4_0 --img_dir <data> \\
        --train_dataset_file <data>/annotations/train.json --val_dataset_file <data>/annotations/val.json \\
        --backbone resnet18 --patch_size 512 --returned_layers 1 2 --z_slice_count 7 \\
        --fusion_type cross_attention --head_type standard --sample_slides continuous \\
        --sample_coords continuous --batch_size 4 --grad_accum_batches 4 --early_stopping
"""
import argparse
import pickle
import pprint

from helicobacter.datamodule import DetectionDataModule, ZStackDetectionDataModule
from helicobacter.factory import CONFIG_MAPPING, Z_STACK_DETECTORS, ConfigCreator, ModelFactory
from helicobacter.inference import default_mode
from helicobacter.training import (
    add_experiment_args, fit, finish_run, make_run_dir, scheduler_arg, setup_logger)


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    g = parser.add_argument_group('data')
    g.add_argument("--img_dir",             type=str, required=True, help="Folder with the ROI OME-TIFFs and manifest.csv.")
    g.add_argument("--train_dataset_file",  type=str, required=True, help="Training annotation JSON (train.json or a pseudo-label file).")
    g.add_argument("--val_dataset_file",    type=str, required=True, help="Validation annotation JSON (val.json).")
    g.add_argument("--box_format",          type=str, default='xyxy')
    g.add_argument("--patch_size",          type=int, default=1024, help="Side length of the training / inference patches.")
    g.add_argument("--default_frame",       type=int, default=16, help="Centre plane of the z-window / plane of the 2D baseline.")
    g.add_argument("--sample_slides",       type=str, default='random', help="random (draw --num_train_samples slides) or continuous (all slides).")
    g.add_argument("--sample_coords",       type=str, default='random', help="random (one patch per drawn slide) or continuous (sliding window).")
    g.add_argument("--sample_slices",       type=str, default=None, help="Planes per sample. Z-stack models: z_range (default) or random window. 2D baseline: default (plane --default_frame, default), random (any plane) or range (planes 13-19).")
    g.add_argument("--z_slice_count",       type=int, default=5, help="Planes per sample (z-stack models); sets num_z_slices.")
    g.add_argument("--z_sampling_mode",     type=str, default='centered', help="centered or random z-window.")
    g.add_argument("--use_soft_labels",     action="store_true", help="Train on the soft labels of a pseudo-label JSON.")

    g = parser.add_argument_group('model')
    g.add_argument("--model",               type=str, default='FCOS', choices=list(CONFIG_MAPPING), help="Detector.")
    g.add_argument("--backbone",            type=str, default='resnext50_32x4d')
    g.add_argument("--weights",             type=str, default='IMAGENET1K_V2', help="Torchvision ImageNet weights of the backbone.")
    g.add_argument("--num_classes",         type=int, default=1)
    g.add_argument("--returned_layers",     type=int, nargs='+', default=[1, 2, 3, 4], help="ResNet stages fed to the FPN / neck.")
    g.add_argument("--extra_blocks",        action='store_true', help="Adds the P6/P7 levels to the FPN (FCOS variants).")
    g.add_argument("--det_thresh",          type=float, default=0.05, help="Initial score threshold (tuned afterwards).")
    g.add_argument("--normalize_stats",     type=str, default=None, help="Pickle with 'mean' / 'std' (ImageNet statistics if not given).")
    g.add_argument("--backbone_type",       type=str, default='attention_fusion', choices=['attention_fusion', '3d_stem'], help="Z-stack fusion backbone.")
    g.add_argument("--fusion_type",         type=str, default='spatial_channel', choices=['spatial_channel', 'channel', 'spatial', 'cross_attention'], help="Attention fusion variant.")
    g.add_argument("--head_type",           type=str, default='soft', choices=['standard', 'soft', 'qfl'], help="ZStackFCOS head.")
    g.add_argument("--anchor_scale",        type=int, default=1, help="ZStackFCOS anchor size = stride * anchor_scale.")
    g.add_argument("--matcher",             type=str, default='standard', choices=['atss', 'standard', 'simota'], help="ZStackFCOS label assignment.")
    g.add_argument("--atss_anchor_scale",   type=float, default=8.0, help="ATSS: side of the virtual square anchor (in strides).")
    g.add_argument("--simota_center_radius", type=float, default=2.5, help="SimOTA center-prior radius in FPN strides.")
    g.add_argument("--simota_candidate_k",  type=int, default=10, help="SimOTA: top IoUs used to estimate dynamic-k.")
    g.add_argument("--simota_iou_weight",   type=float, default=3.0, help="SimOTA: weight of the IoU term in the cost.")
    g.add_argument("--no_simota_soft_weight", dest='simota_soft_weight', action='store_false', help="SimOTA: do not let soft labels modulate the assignment.")
    parser.set_defaults(simota_soft_weight=True)
    g.add_argument("--num_queries",         type=int, default=300, help="ZStackRTDETR object queries.")
    g.add_argument("--num_decoder_layers",  type=int, default=6, help="ZStackRTDETR decoder layers.")

    g = parser.add_argument_group('post-training inference')
    g.add_argument("--mode",                type=str, default=None, choices=['2d', '3d'], help="Inference mode for the threshold tuning (default: 3d for z-stack models, 2d for FCOS).")

    add_experiment_args(parser)
    return parser.parse_args()


def build_settings(args, means, stds) -> dict:
    """Config entries (see ``factory.py``) of the model described by the arguments."""
    settings = {
        'model_name': args.run_name,
        'detector': args.model,
        'backbone': args.backbone,
        'weights': args.weights,
        'checkpoint': '',
        'det_thresh': args.det_thresh,
        'num_classes': args.num_classes,
        'extra_blocks': args.extra_blocks,
        'returned_layers': args.returned_layers,
        'patch_size': args.patch_size,
        'means': means,
        'stds': stds,
    }
    if args.model in Z_STACK_DETECTORS:
        settings.update({
            'num_z_slices': args.z_slice_count,
            'backbone_type': args.backbone_type,
            'fusion_type': args.fusion_type,
        })
    if args.model == 'ZStackFCOS':
        settings.update({
            'head_type': args.head_type,
            'anchor_scale': args.anchor_scale,
            'atss_anchor_scale': args.atss_anchor_scale,
            'matcher': args.matcher,
            'simota_center_radius': args.simota_center_radius,
            'simota_candidate_k': args.simota_candidate_k,
            'simota_iou_weight': args.simota_iou_weight,
            'simota_soft_weight': args.simota_soft_weight,
        })
    if args.model == 'ZStackRTDETR':
        settings.update({
            'num_queries': args.num_queries,
            'num_decoder_layers': args.num_decoder_layers,
        })
    return settings


def train(args):
    run_dir = make_run_dir(args)
    logger = setup_logger(run_dir)
    logger.info(f"Run directory: {run_dir}")
    logger.info(f"Arguments: {vars(args)}")

    if args.normalize_stats is not None:
        with open(args.normalize_stats, 'rb') as f:
            stats = pickle.load(f)
        means, stds = stats['mean'], stats['std']
        logger.info(f"Loaded normalization stats: means {means}, stds {stds}")
    else:
        means = stds = None

    # model
    config = ConfigCreator.create(build_settings(args, means, stds))
    module_kwargs = {
        'batch_size': args.batch_size,
        'lr': args.lr,
        'optimizer': args.optimizer,
        'scheduler': scheduler_arg(args.scheduler),
        'warmup_iters': args.warmup_iters,
    }
    model = ModelFactory.create(config, module_kwargs, trainable_backbone_layers=args.trainable_backbone_layers)
    logger.info(f"Created {args.model}")
    pprint.pprint(config)

    # data
    if args.model in Z_STACK_DETECTORS:
        dm = ZStackDetectionDataModule(
            img_dir=args.img_dir,
            train_json_file=args.train_dataset_file,
            val_json_file=args.val_dataset_file,
            sample_slices=args.sample_slices or 'z_range',
            sample_slides=args.sample_slides,
            sample_coords=args.sample_coords,
            z_slice_count=args.z_slice_count,
            z_sampling_mode=args.z_sampling_mode,
            default_center_slice=args.default_frame,
            num_train_samples=args.num_train_samples,
            num_val_samples=args.num_val_samples,
            patch_size=args.patch_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_soft_labels=args.use_soft_labels,
        )
    else:
        dm = DetectionDataModule(
            img_dir=args.img_dir,
            train_json_file=args.train_dataset_file,
            val_json_file=args.val_dataset_file,
            box_format=args.box_format,
            sample_slices=args.sample_slices or 'default',
            sample_coords=args.sample_coords,
            sample_slides=args.sample_slides,
            default_frame=args.default_frame,
            num_train_samples=args.num_train_samples,
            num_val_samples=args.num_val_samples,
            patch_size=args.patch_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )

    checkpoint_callback = fit(model, dm, args, run_dir, logger)

    if args.fast_dev_run:
        logger.info("fast_dev_run: skipping config save and threshold optimization")
        return

    # The thresholds are tuned over the same plane window the model was trained on.
    start = args.default_frame - args.z_slice_count // 2
    finish_run(config, checkpoint_callback.best_model_path, args, run_dir, logger,
               z_range=(start, start + args.z_slice_count), mode=args.mode or default_mode(config))
    logger.info("Training process completed successfully")


if __name__ == "__main__":
    train(get_args())
    print('End of script.')
