"""Lovasz-Softmax and Jaccard hinge loss in PyTorch.

Adapted from the MIT-licensed implementation by Maxim Berman (2018),
ESAT-PSI, KU Leuven.
"""

import torch


class IoULovaszLoss(torch.nn.Module):
    """Compute instance-mask IoU loss from predicted center embeddings."""

    def __init__(self, variance, embeddings_only, fg_classes):
        super().__init__()
        self.variance = variance
        self.embeddings_only = embeddings_only
        self.fg_classes = fg_classes

    def forward(self, points, target, sem_target, embeddings, voxel_resolution=1):
        iou_losses = []
        for batch_index, ground_truth in enumerate(target):
            semantic_labels = torch.as_tensor(
                sem_target[batch_index], device=ground_truth.device
            )

            if self.embeddings_only:
                embedding = embeddings.features_at(batch_index)
            else:
                embedding = (
                    embeddings.features_at(batch_index)
                    + points.coordinates_at(batch_index) * voxel_resolution
                )

            for semantic_class in self.fg_classes:
                semantic_mask = torch.zeros_like(ground_truth.squeeze())
                semantic_mask[semantic_labels.squeeze() == semantic_class] = 1

                for instance_id in torch.unique(ground_truth):
                    instance_selector = ground_truth == instance_id
                    instance_semantics = semantic_labels[instance_selector]
                    if len(instance_semantics) == 0:
                        continue
                    if semantic_class != instance_semantics[0].item():
                        continue

                    point_selector = instance_selector[:, 0]
                    instance_center = embedding[point_selector].mean(
                        dim=0, keepdim=True
                    )
                    distance = torch.norm(instance_center - embedding, dim=1, p=2.0)
                    soft_mask = torch.exp(
                        -(distance**2) / (2 * self.variance)
                    ) * semantic_mask
                    iou_losses.append(
                        lovasz_softmax_flat(
                            soft_mask.unsqueeze(1),
                            instance_selector.float().squeeze(),
                        )
                    )

        if iou_losses:
            return torch.stack(iou_losses).mean()
        return embeddings.F.new_zeros(())


def lovasz_grad(gt_sorted):
    """Compute the gradient of the Lovasz extension."""
    num_points = len(gt_sorted)
    ground_truth_sum = gt_sorted.sum()
    intersection = ground_truth_sum - gt_sorted.float().cumsum(0)
    union = ground_truth_sum + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if num_points > 1:
        jaccard[1:num_points] = jaccard[1:num_points] - jaccard[:-1]
    return jaccard


def lovasz_softmax_flat(probabilities, labels):
    """Compute flat binary Lovasz loss for one soft instance mask."""
    if probabilities.numel() == 0:
        return probabilities * 0.0

    class_prediction = probabilities[:, 0]
    errors = (labels - class_prediction).abs()
    errors_sorted, permutation = torch.sort(errors, descending=True)
    foreground_sorted = labels[permutation]
    return torch.dot(errors_sorted, lovasz_grad(foreground_sorted))
