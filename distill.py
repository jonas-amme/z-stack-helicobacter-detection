"""Train a single-plane student by distilling a trained z-stack teacher.

The teacher is loaded from the YAML config written by ``train.py``. The student is built as the
*closest possible* single-plane counterpart: every architecture parameter (backbone,
returned_layers, fusion_type, head_type, num_queries, ...) is copied from the teacher config and
only ``num_z_slices`` drops to 1. That keeps capacity, neck and head matched, so a
teacher-vs-student comparison isolates the contribution of z-information rather than
confounding it with architecture.

The datamodule still serves full z-stacks: the teacher consumes the stack, and the student's
single plane is carved out of that same tensor at train time.

Example:
    python distill.py --teacher_config models/a4_0/ZStackFCOS_a4_0.yaml --run_name a4_0_distilled \\
        --img_dir <data> --train_dataset_file <data>/annotations/train.json \\
        --val_dataset_file <data>/annotations/val.json --w_feat 1.0 --init_from_teacher

The resulting checkpoint and YAML behave like any other run; evaluate the student on the one
plane it reads (``--z_range`` has width 1, the default for a single-plane model):
    python evaluate.py --config_file experiments/a4_0_distilled/ZStackFCOS_a4_0_distilled.yaml \\
        --dataset_file <data>/annotations/val.json --img_dir <data>
"""
import argparse
import dataclasses
import pickle
import pprint

from helicobacter.datamodule import ZStackDetectionDataModule
from helicobacter.distill import DistillationModule, warm_init_from_teacher
from helicobacter.factory import ConfigCreator, ModelFactory
from helicobacter.training import (
    add_experiment_args, fit, finish_run, make_run_dir, scheduler_arg, setup_logger)


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    g = parser.add_argument_group('teacher / data')
    g.add_argument("--teacher_config",      type=str, required=True, help="YAML config of the trained z-stack teacher.")
    g.add_argument("--img_dir",             type=str, required=True, help="Folder with the ROI OME-TIFFs and manifest.csv.")
    g.add_argument("--train_dataset_file",  type=str, required=True)
    g.add_argument("--val_dataset_file",    type=str, required=True)
    g.add_argument("--box_format",          type=str, default='xyxy')
    g.add_argument("--default_frame",       type=int, default=16, help="Centre plane of the teacher's z-window; the plane of the single-plane student at inference.")
    g.add_argument("--sample_slides",       type=str, default='continuous')
    g.add_argument("--sample_coords",       type=str, default='continuous')
    g.add_argument("--sample_slices",       type=str, default='z_range')
    g.add_argument("--z_sampling_mode",     type=str, default='centered')
    g.add_argument("--use_soft_labels",     action="store_true")
    g.add_argument("--normalize_stats",     type=str, default=None, help="Pickle with 'mean' / 'std'; defaults to the teacher's.")

    g = parser.add_argument_group('distillation')
    g.add_argument("--w_hard",              type=float, default=1.0, help="Weight on the student's detection loss.")
    g.add_argument("--w_feat",              type=float, default=1.0, help="Weight on feature imitation. 0 disables it.")
    g.add_argument("--feature_point",       type=str, default='backbone', choices=['backbone', 'neck'], help="Where to imitate features. 'neck' is RT-DETR only (hybrid encoder).")
    g.add_argument("--fg_weight",           type=float, default=1.0, help="Feature-loss weight inside GT boxes (1.0 = uniform). ~5 focuses transfer on bacteria.")
    g.add_argument("--normalize_feats",     action="store_true", help="Standardize features per level before comparing.")
    g.add_argument("--no_distill_boxes",    dest='distill_boxes', action='store_false', help="Disable merging teacher detections into the targets.")
    parser.set_defaults(distill_boxes=True)
    g.add_argument("--merge_iou_thresh",    type=float, default=0.3, help="Teacher boxes overlapping a GT box above this IoU are dropped.")
    g.add_argument("--max_teacher_boxes",   type=int, default=100, help="Cap on distilled boxes per patch.")
    g.add_argument("--student_plane",       type=str, default='random', choices=['random', 'center'], help="Which plane the student sees during training.")
    g.add_argument("--init_from_teacher",   action="store_true", help="Initialise the student from every shape-compatible teacher tensor.")
    g.add_argument("--weights",             type=str, default='IMAGENET1K_V1', help="Student backbone pretraining (overwritten where --init_from_teacher applies).")
    g.add_argument("--det_thresh",          type=float, default=0.05, help="Initial score threshold of the student (tuned afterwards).")

    add_experiment_args(parser)
    parser.set_defaults(run_name='distill_0')
    return parser.parse_args()


def distill(args):
    run_dir = make_run_dir(args)
    logger = setup_logger(run_dir, 'distillation')
    logger.info(f"Run directory: {run_dir}")
    logger.info(f"Arguments: {vars(args)}")

    # ---- teacher --------------------------------------------------------- #
    logger.info(f"Loading teacher from {args.teacher_config}")
    teacher_config = ConfigCreator.load(args.teacher_config)
    if not hasattr(teacher_config, 'num_z_slices'):
        raise ValueError(f"distillation expects a z-stack teacher, got {teacher_config.detector}")
    teacher = ModelFactory.load(teacher_config).model
    teacher.eval().requires_grad_(False)
    logger.info(
        f"Teacher: {teacher_config.detector} / {teacher_config.backbone} / "
        f"{teacher_config.backbone_type}+{teacher_config.fusion_type} / Z={teacher_config.num_z_slices}"
    )

    # The student must normalise like the teacher, otherwise feature imitation compares
    # differently normalised pixels.
    if args.normalize_stats is not None:
        with open(args.normalize_stats, 'rb') as f:
            stats = pickle.load(f)
        means, stds = stats['mean'], stats['std']
    else:
        means, stds = teacher_config.means, teacher_config.stds

    # ---- student --------------------------------------------------------- #
    student_config = dataclasses.replace(
        teacher_config,
        model_name=args.run_name,
        weights=args.weights,
        checkpoint='',
        det_thresh=args.det_thresh,
        nms_thresh=0.3,
        means=means,
        stds=stds,
        num_z_slices=1,
    )
    student = ModelFactory.build(student_config, trainable_backbone_layers=args.trainable_backbone_layers)
    logger.info(f"Created single-plane student ({student_config.detector}, num_z_slices=1)")
    pprint.pprint(student_config)

    if args.init_from_teacher:
        n_ok, n_skip, covered = warm_init_from_teacher(student, teacher)
        logger.info(f"Warm init from teacher: {n_ok} tensors copied, {n_skip} skipped "
                    f"({covered:.1%} of student parameters covered)")

    n_teacher = sum(p.numel() for p in teacher.parameters())
    n_student = sum(p.numel() for p in student.parameters())
    logger.info(f"Parameters: teacher {n_teacher/1e6:.2f}M, student {n_student/1e6:.2f}M")

    # ---- lightning module / data ----------------------------------------- #
    module = DistillationModule(
        student=student,
        teacher=teacher,
        w_hard=args.w_hard,
        w_feat=args.w_feat,
        feature_point=args.feature_point,
        fg_weight=args.fg_weight,
        normalize_feats=args.normalize_feats,
        distill_boxes=args.distill_boxes,
        teacher_score_thresh=teacher_config.det_thresh,   # the teacher's tuned operating point
        merge_iou_thresh=args.merge_iou_thresh,
        max_teacher_boxes=args.max_teacher_boxes,
        student_plane=args.student_plane,
        batch_size=args.batch_size,
        lr=args.lr,
        optimizer=args.optimizer,
        scheduler=scheduler_arg(args.scheduler),
        warmup_iters=args.warmup_iters,
    )

    # z_slice_count stays at the TEACHER's Z: the datamodule serves full stacks and the
    # student's plane is carved out of them inside the training step.
    dm = ZStackDetectionDataModule(
        img_dir=args.img_dir,
        train_json_file=args.train_dataset_file,
        val_json_file=args.val_dataset_file,
        sample_slices=args.sample_slices,
        sample_slides=args.sample_slides,
        sample_coords=args.sample_coords,
        z_slice_count=teacher_config.num_z_slices,
        z_sampling_mode=args.z_sampling_mode,
        default_center_slice=args.default_frame,
        num_train_samples=args.num_train_samples,
        num_val_samples=args.num_val_samples,
        patch_size=teacher_config.patch_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_soft_labels=args.use_soft_labels,
    )

    checkpoint_callback = fit(module, dm, args, run_dir, logger)

    if args.fast_dev_run:
        logger.info("fast_dev_run: skipping config save and threshold optimization")
        return

    # The student reads one plane, so the inference z_range has width 1.
    finish_run(student_config, checkpoint_callback.best_model_path, args, run_dir, logger,
               z_range=(args.default_frame, args.default_frame + 1), mode='3d')
    logger.info("Distillation pipeline completed successfully")


if __name__ == "__main__":
    distill(get_args())
    print('End of script.')
