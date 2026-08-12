import os

import numpy as np
import open3d as o3d
import torch
from torch.utils.data import Dataset

from datasets.tf import color_jitter, elastic_distortion, get_geom_aug


class HOPSDataset(Dataset):
    """Load HOPS point clouds and their hierarchical panoptic labels."""

    def __init__(self, data_path, config, split="train", overfit=False):
        self.cfg = config
        self.overfit = overfit
        self.split = "train" if overfit else split
        split_path = os.path.join(data_path, self.split)

        if not os.path.isdir(split_path):
            raise FileNotFoundError(f"HOPS split directory not found: {split_path}")

        self.pcd_full_path = []
        for sensor in sorted(os.listdir(split_path)):
            sensor_path = os.path.join(split_path, sensor)
            if not os.path.isdir(sensor_path):
                continue
            point_clouds = [
                name for name in sorted(os.listdir(sensor_path))
                if name.lower().endswith(".ply")
            ]
            self.pcd_full_path.extend(absolute_paths(sensor_path, point_clouds))

        if not self.pcd_full_path:
            raise FileNotFoundError(f"No PLY point clouds found under: {split_path}")

        self.do_augmentation = self.split == "train" and not self.overfit

    def __len__(self):
        return 1 if self.overfit else len(self.pcd_full_path)

    def __getitem__(self, index):
        pcd_path = self.pcd_full_path[index]
        sensor = os.path.basename(os.path.dirname(pcd_path))
        if sensor.lower() == "sfm":
            sensor = "SFM"

        pcd = o3d.t.io.read_point_cloud(pcd_path)

        if self.do_augmentation:
            downsample_cfg = self.cfg["transform"]["downsample"]
            sampling_ratio = np.random.uniform(
                downsample_cfg["min_ratio"], downsample_cfg["max_ratio"]
            )
            pcd = pcd.random_down_sample(sampling_ratio=sampling_ratio)

        pcd = self.translate_pcd(pcd)

        if self.do_augmentation:
            pcd.transform(get_geom_aug(self.cfg))
            pcd.point["colors"] = color_jitter(self.cfg, pcd.point["colors"])
            points = pcd.point["positions"].numpy()
            granularity = np.random.uniform(low=0.01, high=0.1)
            try:
                points = elastic_distortion(
                    points.astype("float32"), granularity, granularity * 2
                )
                pcd.point["positions"] = o3d.core.Tensor(points)
            except IndexError:
                pass

        pcd = self.normalize_pcd(pcd)
        item = {
            "path": pcd_path,
            "sensor": sensor,
            "points": self.o3d_to_torch(pcd.point["positions"], "float32"),
            "colors": self.o3d_to_torch(pcd.point["colors"], "float32"),
        }

        if self.split == "test":
            num_points = len(item["points"])
            item.update({
                "semantic": torch.zeros((num_points, 1)),
                "instance": torch.zeros((num_points, 1)),
                "semantic_h": torch.zeros((num_points, 1)),
                "instance_h": torch.zeros((num_points, 1)),
            })
        else:
            item.update({
                "semantic": self.o3d_to_torch(pcd.point["semantic"]),
                "instance": self.o3d_to_torch(pcd.point["instance"]),
                "semantic_h": self.o3d_to_torch(pcd.point["semantic_h"]),
                "instance_h": self.o3d_to_torch(pcd.point["instance_h"]),
            })

        # Convert HOPS labels to the zero-based convention used by the model.
        item["semantic"] -= 1
        item["semantic"][item["semantic"] < 0] = -1
        item["semantic"][item["semantic"] >= 6] = -1
        item["semantic_h"] -= 1
        item["semantic"][item["semantic"] < 0] = 0
        item["semantic_h"][item["semantic_h"] < 0] = 0
        return item

    @staticmethod
    def collate(batch):
        collated = {key: [] for key in batch[0]}
        for key in collated:
            for sample in batch:
                value = sample[key]
                collated[key].append(value if isinstance(value, str) else value.numpy())
        return collated

    @staticmethod
    def o3d_to_torch(value, dtype="uint8"):
        return torch.from_numpy(value.numpy().astype(dtype))

    @staticmethod
    def translate_pcd(pcd):
        try:
            semantic = pcd.point["semantic"].numpy()[:, 0]
            soil = pcd.point["positions"].numpy()[semantic == 2]
            center = np.mean(soil, axis=0)
            if not np.all(np.isfinite(center)):
                raise ValueError("The ground subset is empty.")
        except (KeyError, IndexError, RuntimeError, ValueError):
            center = np.mean(pcd.point["positions"].numpy(), axis=0)
        return pcd.translate(-center)

    @staticmethod
    def normalize_pcd(pcd):
        positions = pcd.point["positions"]
        max_bound = pcd.get_max_bound()[-1]
        min_bound = pcd.get_min_bound()[-1]
        pcd.point["positions"] = (positions - min_bound) / (max_bound - min_bound)
        return pcd


def absolute_paths(directory, file_names):
    return [os.path.join(directory, name) for name in file_names]
