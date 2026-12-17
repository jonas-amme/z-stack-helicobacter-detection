"""Helpers shared by ``train.py`` and ``distill.py``: run directory, logging, trainer, post-training tuning."""
import argparse
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.callbacks.progress import TQDMProgressBar
from lightning.pytorch.loggers import CSVLogger, Logger, WandbLogger

from .factory import ModelConfig
from .optimize import IMAGE_NMS_GRID, DET_MIN, optimize_nms


def add_experiment_args(parser: argparse.ArgumentParser) -> None:
    """Arguments of the experiment bookkeeping and the Lightning trainer (shared by train / distill)."""
    g = parser.add_argument_group('experiment')
    g.add_argument("--exp_dir",       type=str, default='experiments', help="Directory that receives one sub-directory per run.")
    g.add_argument("--run_name",      type=str, default='exp_0', help="Run directory name (within exp_dir); also the checkpoint name.")
    g.add_argument("--logger",        type=str, default='csv', choices=['csv', 'wandb'], help="Experiment logger.")
    g.add_argument("--project",       type=str, default='Helicobacter', help="WandB project name (--logger wandb).")
    g.add_argument("--entity",        type=str, default=None, help="WandB entity / username (--logger wandb).")

    g = parser.add_argument_group('trainer')
    g.add_argument("--accelerator",         type=str, default='gpu', help="Lightning accelerator (gpu or cpu).")
    g.add_argument("--batch_size",          type=int, default=8)
    g.add_argument("--early_stopping",      action="store_true", help="Stop when val/map has not improved for --patience epochs.")
    g.add_argument("--patience",            type=int, default=20)
    g.add_argument("--fast_dev_run",        action="store_true", help="One batch of train/val; no config is written and no thresholds are tuned.")
    g.add_argument("--gradient_clip_val",   type=int, default=1)
    g.add_argument("--grad_accum_batches",  type=int, default=1)
    g.add_argument("--lr",                  type=float, default=1e-4)
    g.add_argument("--max_epochs",          type=int, default=150)
    g.add_argument("--optimizer",           type=str, default='AdamW', choices=['SGD', 'Adam', 'AdamW'])
    g.add_argument("--scheduler",           type=str, default='LinearWarmupCosineAnnealingLR', help="LinearWarmupCosineAnnealingLR, CosineAnnealingLR or None.")
    g.add_argument("--warmup_iters",        type=int, default=3, help="Warm-up epochs of LinearWarmupCosineAnnealingLR.")
    g.add_argument("--top_k",               type=int, default=1, help="Number of best (val/map) checkpoints to keep.")
    g.add_argument("--reload_epochs",       type=int, default=1, help="Re-sample the training patches every n epochs.")
    g.add_argument("--num_train_samples",   type=int, default=1024, help="Patches per epoch (random sampling).")
    g.add_argument("--num_val_samples",     type=int, default=512)
    g.add_argument("--num_workers",         type=int, default=0)
    g.add_argument("--trainable_backbone_layers", type=int, default=5)

    g = parser.add_argument_group('post-training threshold tuning (optimize_nms)')
    g.add_argument("--device",    type=str, default='cuda', help="Device of the post-training inference.")
    g.add_argument("--overlap",   type=float, default=0.3, help="Patch overlap of the post-training inference.")
    g.add_argument("--overwrite", action="store_true", help="Ignore a cached prediction file.")


def scheduler_arg(value: Optional[str]) -> Optional[str]:
    """``--scheduler None`` -> no scheduler."""
    return None if value in (None, 'None', 'none', '') else value


def setup_logger(run_dir: Path, name: str = 'helicobacter') -> logging.Logger:
    """Logs to the console and to ``<run_dir>/logs/<run>_<timestamp>.log``."""
    log_dir = run_dir.joinpath('logs')
    log_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_dir.joinpath(f'{run_dir.name}_{timestamp}.log')),
            logging.StreamHandler(),
        ],
    )
    return logging.getLogger(name)


def make_run_dir(args: argparse.Namespace) -> Path:
    run_dir = Path(args.exp_dir).joinpath(args.run_name)
    run_dir.mkdir(exist_ok=True, parents=True)
    return run_dir


def make_experiment_logger(args: argparse.Namespace, run_dir: Path) -> Optional[Logger]:
    if args.fast_dev_run:
        return None
    if args.logger == 'wandb':
        wandb_logger = WandbLogger(project=args.project, name=args.run_name, entity=args.entity)
        wandb_logger.experiment.config.update(args)
        return wandb_logger
    return CSVLogger(save_dir=str(run_dir), name='metrics', version='')


def fit(module: pl.LightningModule, datamodule: pl.LightningDataModule, args: argparse.Namespace,
        run_dir: Path, logger: logging.Logger) -> ModelCheckpoint:
    """Trains ``module`` and returns the checkpoint callback (``best_model_path`` is the best ``val/map``)."""
    exp_logger = make_experiment_logger(args, run_dir)
    if isinstance(exp_logger, WandbLogger):
        exp_logger.watch(module, log='all')

    checkpoint_callback = ModelCheckpoint(
        dirpath=run_dir, monitor='val/map', mode='max',
        save_top_k=args.top_k, filename=args.run_name)
    callbacks = [checkpoint_callback, TQDMProgressBar(refresh_rate=10), LearningRateMonitor(logging_interval='step')]
    if args.early_stopping:
        callbacks.append(EarlyStopping(monitor='val/map', patience=args.patience, mode='max'))

    trainer = pl.Trainer(
        fast_dev_run=args.fast_dev_run,
        max_epochs=args.max_epochs,
        accelerator=args.accelerator,
        logger=exp_logger if exp_logger is not None else False,
        reload_dataloaders_every_n_epochs=args.reload_epochs,
        callbacks=callbacks,
        gradient_clip_val=args.gradient_clip_val,
        accumulate_grad_batches=args.grad_accum_batches,
    )

    logger.info("Starting training")
    trainer.fit(module, datamodule=datamodule)
    logger.info("Training completed")

    if isinstance(exp_logger, WandbLogger):
        import wandb
        wandb.finish()
    return checkpoint_callback


def finish_run(config: ModelConfig, checkpoint_path: str, args: argparse.Namespace, run_dir: Path,
               logger: logging.Logger, z_range: Tuple[int, int], mode: Optional[str]) -> Path:
    """Writes the model YAML (checkpoint path relative to it) and tunes ``nms_thresh`` / ``det_thresh`` on the val set."""
    config.checkpoint = os.path.relpath(checkpoint_path, run_dir)
    save_path = run_dir.joinpath(f"{config.detector}_{args.run_name}.yaml")
    config.save(save_path)
    logger.info(f"Saved model config: {save_path}")

    logger.info("Starting NMS + threshold optimization")
    optimize_nms(
        config_file=save_path,
        dataset=args.val_dataset_file,
        img_dir=args.img_dir,
        mode=mode,
        z_range=z_range,
        default_frame=args.default_frame,
        det_min=DET_MIN,
        image_nms_grid=IMAGE_NMS_GRID,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        overlap=args.overlap,
        device=args.device,
        overwrite=args.overwrite,
        box_format=args.box_format,
        logger=logger,
    )
    return save_path
