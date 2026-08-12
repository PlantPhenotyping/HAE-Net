"""Semantic and hierarchical panoptic evaluation utilities."""

import json
import os

import torch
from torchmetrics import JaccardIndex
from torchmetrics.detection import PanopticQuality


TASKS = {"pq", "pq_h", "both"}
STUFF_IDS = [1, 2, 5]
THINGS_IDS = [3, 4]
PQ_ORDER = torch.tensor(THINGS_IDS + STUFF_IDS).long()


class Metrics:
    """Accumulate semantic, panoptic, and tree-level panoptic metrics."""

    def __init__(self, task="pq", device="cuda:0", path_to_save=None):
        if task not in TASKS:
            raise ValueError(f"task must be one of {sorted(TASKS)}")

        self.task = task
        self.path_to_save_ = path_to_save
        self.sensor_list = ["TLS", "UAV", "UGV", "SFM"]
        self.metrics = {
            sensor: {
                "iou": JaccardIndex(
                    task="multiclass",
                    num_classes=6,
                    ignore_index=0,
                    average="none",
                ).to(device),
                "pq_h": PanopticQuality(
                    things=[1],
                    stuffs=[0],
                    allow_unknown_preds_category=True,
                    return_sq_and_rq=False,
                    return_per_class=False,
                ).to(device),
                "pq": PanopticQuality(
                    things=THINGS_IDS,
                    stuffs=STUFF_IDS,
                    allow_unknown_preds_category=True,
                    return_sq_and_rq=False,
                    return_per_class=True,
                ).to(device),
            }
            for sensor in self.sensor_list
        }

    def update(
        self,
        sem_pred=None,
        sem_target=None,
        ins_pred=None,
        ins_target=None,
        sem_h_pred=None,
        sem_h_target=None,
        ins_h_pred=None,
        ins_h_target=None,
        sensor="TLS",
    ):
        sensor = sensor.upper()
        if sensor not in self.metrics:
            raise ValueError(f"Unknown sensor '{sensor}'.")

        if self.task in {"both", "pq"}:
            pan_pred = torch.vstack((sem_pred, ins_pred)).T.unsqueeze(0)
            pan_target = torch.vstack((sem_target, ins_target)).T.unsqueeze(0)
            self.metrics[sensor]["iou"](sem_pred, sem_target)
            self.metrics[sensor]["pq"](pan_pred, pan_target)

        if self.task in {"both", "pq_h"}:
            pan_h_pred = torch.vstack((sem_h_pred, ins_h_pred)).T.unsqueeze(0)
            pan_h_target = torch.vstack((sem_h_target, ins_h_target)).T.unsqueeze(0)
            self.metrics[sensor]["pq_h"](pan_h_pred, pan_h_target)

    def compute(self, phase, dump=True):
        output = {
            sensor: {
                "ious": None,
                "miou": None,
                "pqs": None,
                "mpq": None,
                "pqh": None,
            }
            for sensor in self.sensor_list
        }

        for sensor in self.sensor_list:
            sensor_metrics = self.metrics[sensor]
            if self.task in {"both", "pq"} and sensor_metrics["pq"].update_count > 0:
                ious = sensor_metrics["iou"].compute().cpu()
                pqs = sensor_metrics["pq"].compute()[0].cpu()
                pqs = pqs[PQ_ORDER - 1]
                output[sensor]["ious"] = (ious * 100).tolist()
                output[sensor]["miou"] = (ious[1:].mean() * 100).item()
                output[sensor]["pqs"] = (pqs * 100).tolist()
                output[sensor]["mpq"] = (pqs.mean() * 100).item()

            if self.task in {"both", "pq_h"} and sensor_metrics["pq_h"].update_count > 0:
                pq_h = sensor_metrics["pq_h"].compute().cpu()
                output[sensor]["pqh"] = (pq_h * 100).item()

        if dump:
            self.dump(output, phase)
        self.reset()
        return output

    @property
    def path_to_save(self):
        return self.path_to_save_

    @path_to_save.setter
    def path_to_save(self, value):
        self.path_to_save_ = value

    def reset(self):
        for sensor_metrics in self.metrics.values():
            sensor_metrics["iou"].reset()
            sensor_metrics["pq"].reset()
            sensor_metrics["pq_h"].reset()

    def dump(self, metrics, phase):
        output_directory = self.path_to_save_ or "."
        os.makedirs(output_directory, exist_ok=True)
        output_path = os.path.join(output_directory, f"metrics_{phase}.json")
        with open(output_path, "w", encoding="utf-8") as stream:
            json.dump(metrics, stream, indent=2)
        print(f"Evaluation metrics written to {output_path}")
