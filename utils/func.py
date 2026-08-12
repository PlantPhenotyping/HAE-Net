import numpy as np
import torch
import MinkowskiEngine as ME
from pytorch_lightning.callbacks import EarlyStopping


def build_tensor_field(batch, voxel_resolution=0.1):
    """Create a quantized MinkowskiEngine tensor field from a point-cloud batch."""
    return ME.TensorField(
        features=torch.from_numpy(np.concatenate(batch["feats"], axis=0)).float(),
        coordinates=ME.utils.batched_coordinates(
            [np.asarray(points) / voxel_resolution for points in batch["points"]],
            dtype=torch.float32,
        ),
        quantization_mode=ME.SparseTensorQuantizationMode.UNWEIGHTED_AVERAGE,
        minkowski_algorithm=ME.MinkowskiAlgorithm.SPEED_OPTIMIZED,
        device="cuda",
    )


class EarlyStoppingWithWarmup(EarlyStopping):
    """Delay early-stopping checks until a fixed number of warm-up epochs."""

    def __init__(self, warmup=10, patience=3, **kwargs):
        super().__init__(patience=warmup + patience + 1, **kwargs)
        self.warmup = warmup
        self.patience_after_warmup = patience

    def on_validation_end(self, trainer, pl_module):
        if trainer.current_epoch > self.warmup + self.patience_after_warmup + 1:
            self.patience = self.patience_after_warmup
        if trainer.current_epoch < self.warmup:
            return
        if self._check_on_train_epoch_end or self._should_skip_check(trainer):
            return
        self._run_early_stopping_check(trainer)
