from pathlib import Path

import click
import yaml
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.loggers import TensorBoardLogger

from datasets.dataloader import HOPSDataModule
from models.hae_net import HAENet


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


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
    required=True,
    help="Path to a HAE-Net checkpoint.",
)
@click.option(
    "--data-path",
    "-d",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Override the HOPS root directory.",
)
@click.option("--split", default="val", show_default=True, help="Labeled split to evaluate.")
@click.option(
    "--sensor",
    type=click.Choice(["TLS", "UAV", "UGV", "SFM"], case_sensitive=False),
    default="TLS",
    show_default=True,
)
@click.option("--devices", type=int, default=1, show_default=True, help="Number of GPUs.")
def main(config, weights, data_path, split, sensor, devices):
    """Evaluate a HAE-Net checkpoint on a labeled HOPS split."""
    if split.lower() == "test":
        raise click.UsageError(
            "The public HOPS test split has no ground-truth labels. "
            "Use the labeled validation split for quantitative evaluation."
        )

    cfg = load_yaml(config)
    if data_path is not None:
        cfg["data"]["path"] = str(data_path)
    cfg["data"]["test_split"] = split
    cfg["train"]["n_gpus"] = devices
    cfg["train"]["batch_size"] = 1

    seed_everything(cfg["experiment"]["seed"], workers=True)
    data = HOPSDataModule(cfg)
    model = HAENet.load_from_checkpoint(str(weights), cfg=cfg)
    model.sensor = sensor.upper()

    logger = TensorBoardLogger(
        save_dir="evaluations",
        name=cfg["experiment"]["id"],
        default_hp_metric=False,
    )
    trainer = Trainer(
        accelerator="gpu",
        devices=devices,
        logger=logger,
        num_sanity_val_steps=0,
    )
    trainer.test(model, datamodule=data)


if __name__ == "__main__":
    main()
