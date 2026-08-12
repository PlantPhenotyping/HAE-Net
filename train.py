from pathlib import Path

import click
import yaml
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from datasets.dataloader import HOPSDataModule
from models.hae_net import HAENet
from utils.func import EarlyStoppingWithWarmup


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def build_callbacks(cfg):
    callbacks = [
        ModelCheckpoint(
            monitor="Metrics_ious/miou",
            filename="best-miou-epoch-{epoch:02d}",
            auto_insert_metric_name=False,
            mode="max",
            save_last=True,
        ),
        ModelCheckpoint(
            monitor="Metrics_pqs/mpq",
            filename="best-mpq-epoch-{epoch:02d}",
            auto_insert_metric_name=False,
            mode="max",
        ),
        ModelCheckpoint(
            monitor="Metrics_pqs/pq_h",
            filename="best-pqt-epoch-{epoch:02d}",
            auto_insert_metric_name=False,
            mode="max",
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    early_cfg = cfg["train"].get("early_stopping", {})
    if early_cfg.get("enabled", False):
        callbacks.append(
            EarlyStoppingWithWarmup(
                monitor=early_cfg.get("monitor", "Metrics_pqs/mpq"),
                mode="max",
                warmup=early_cfg.get("warmup", 100),
                patience=early_cfg.get("patience", 50),
                verbose=True,
            )
        )
    return callbacks


@click.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=Path(__file__).parent / "config" / "hae_net.yaml",
    show_default=True,
    help="Path to the YAML configuration file.",
)
@click.option(
    "--weights",
    "-w",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Load model weights without restoring optimizer state.",
)
@click.option(
    "--checkpoint",
    "-ckpt",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Resume a complete training state from a checkpoint.",
)
@click.option("--learning-rate", type=float, default=None, help="Override train.lr.")
@click.option("--max-epochs", type=int, default=None, help="Override train.max_epoch.")
@click.option("--batch-size", type=int, default=None, help="Override train.batch_size.")
@click.option("--devices", type=int, default=None, help="Number of GPUs to use.")
@click.option("--seed", type=int, default=None, help="Override experiment.seed.")
def main(config, weights, checkpoint, learning_rate, max_epochs, batch_size, devices, seed):
    """Train HAE-Net on HOPS."""
    if weights is not None and checkpoint is not None:
        raise click.UsageError("Use either --weights or --checkpoint, not both.")

    cfg = load_yaml(config)
    overrides = {
        "lr": learning_rate,
        "max_epoch": max_epochs,
        "batch_size": batch_size,
        "n_gpus": devices,
    }
    for key, value in overrides.items():
        if value is not None:
            cfg["train"][key] = value
    if seed is not None:
        cfg["experiment"]["seed"] = seed

    seed_everything(cfg["experiment"]["seed"], workers=True)
    data = HOPSDataModule(cfg)
    model = (
        HAENet(cfg)
        if weights is None
        else HAENet.load_from_checkpoint(str(weights), cfg=cfg)
    )

    logger = TensorBoardLogger(
        save_dir="experiments",
        name=cfg["experiment"]["id"],
        default_hp_metric=False,
    )
    trainer = Trainer(
        accelerator="gpu",
        devices=cfg["train"]["n_gpus"],
        logger=logger,
        resume_from_checkpoint=str(checkpoint) if checkpoint is not None else None,
        max_epochs=cfg["train"]["max_epoch"],
        log_every_n_steps=15,
        num_sanity_val_steps=1,
        callbacks=build_callbacks(cfg),
    )
    trainer.fit(model, datamodule=data)


if __name__ == "__main__":
    main()
