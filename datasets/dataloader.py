from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader

from .dataset import HOPSDataset


class HOPSDataModule(LightningDataModule):
    """PyTorch Lightning data module for the HOPS dataset."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.data_cfg = cfg.get("data", {})
        self.data_path = self.data_cfg.get("path", "data/HOPS")
        self.overfit = cfg.get("train", {}).get("overfit", False)

    def setup(self, stage=None):
        if stage in ("fit", None):
            train_split = self.data_cfg.get("train_split", "train")
            val_split = train_split if self.overfit else self.data_cfg.get("val_split", "val")
            self.data_train = HOPSDataset(
                self.data_path, self.cfg, split=train_split, overfit=self.overfit
            )
            self.data_val = HOPSDataset(
                self.data_path, self.cfg, split=val_split, overfit=self.overfit
            )

        if stage in ("test", None):
            test_split = (
                self.data_cfg.get("train_split", "train")
                if self.overfit
                else self.data_cfg.get("test_split", "test")
            )
            self.data_test = HOPSDataset(
                self.data_path, self.cfg, split=test_split, overfit=self.overfit
            )

    def _loader(self, dataset, shuffle):
        train_cfg = self.cfg["train"]
        batch_size = max(1, train_cfg["batch_size"] // train_cfg["n_gpus"])
        return DataLoader(
            dataset,
            batch_size=batch_size,
            collate_fn=dataset.collate,
            num_workers=train_cfg["workers"],
            shuffle=shuffle,
            pin_memory=True,
        )

    def train_dataloader(self):
        return self._loader(self.data_train, shuffle=True)

    def val_dataloader(self):
        return self._loader(self.data_val, shuffle=False)

    def test_dataloader(self):
        return self._loader(self.data_test, shuffle=False)
