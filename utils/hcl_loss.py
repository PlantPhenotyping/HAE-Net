"""Hierarchical consistency loss used by HAE-Net."""

import torch
from torch import nn


class HierarchicalConsistencyLoss(nn.Module):
    """Align child-instance and tree-level aggregate centers within each tree.

    For every valid tree, HCL computes the mean predicted center from the
    standard instance offsets and the mean predicted center from the tree
    offsets. The squared distance between these two aggregate centers is then
    minimized. Labels less than or equal to zero are treated as invalid.
    """

    def __init__(self, reduction="mean"):
        super().__init__()
        if reduction not in {"mean", "sum"}:
            raise ValueError("reduction must be either 'mean' or 'sum'.")
        self.reduction = reduction

    def forward(
        self,
        coords,
        offset_inst,
        offset_tree,
        tree_labels,
        valid_mask=None,
    ):
        """Return HCL for one sample or a padded batch of samples."""
        if coords.dim() == 3:
            total_loss = coords.new_zeros(())
            valid_trees = 0
            for batch_index in range(coords.shape[0]):
                sample_mask = (
                    valid_mask[batch_index] if valid_mask is not None else None
                )
                sample_loss, num_trees = self._compute_single_sample(
                    coords[batch_index],
                    offset_inst[batch_index],
                    offset_tree[batch_index],
                    tree_labels[batch_index],
                    sample_mask,
                )
                total_loss = total_loss + sample_loss
                valid_trees += num_trees

            if valid_trees == 0:
                return coords.new_zeros((), requires_grad=True)
            return total_loss / valid_trees if self.reduction == "mean" else total_loss

        loss, num_trees = self._compute_single_sample(
            coords, offset_inst, offset_tree, tree_labels, valid_mask
        )
        if num_trees == 0:
            return coords.new_zeros((), requires_grad=True)
        return loss / num_trees if self.reduction == "mean" else loss

    @staticmethod
    def _compute_single_sample(
        coords,
        offset_inst,
        offset_tree,
        tree_labels,
        valid_mask=None,
    ):
        if valid_mask is not None:
            valid_indices = valid_mask.bool()
            coords = coords[valid_indices]
            offset_inst = offset_inst[valid_indices]
            offset_tree = offset_tree[valid_indices]
            tree_labels = tree_labels[valid_indices]

        valid_tree_mask = tree_labels > 0
        if not valid_tree_mask.any():
            return coords.new_zeros((), requires_grad=True), 0

        coords = coords[valid_tree_mask]
        offset_inst = offset_inst[valid_tree_mask]
        offset_tree = offset_tree[valid_tree_mask]
        tree_labels = tree_labels[valid_tree_mask]

        instance_centers = coords + offset_inst
        tree_centers = coords + offset_tree
        unique_trees = torch.unique(tree_labels)
        num_trees = len(unique_trees)
        total_loss = coords.new_zeros(())

        for tree_id in unique_trees:
            tree_mask = tree_labels == tree_id
            if tree_mask.sum() < 2:
                continue
            mean_instance_center = instance_centers[tree_mask].mean(dim=0)
            mean_tree_center = tree_centers[tree_mask].mean(dim=0)
            total_loss = total_loss + torch.sum(
                (mean_instance_center - mean_tree_center) ** 2
            )

        return total_loss, num_trees
