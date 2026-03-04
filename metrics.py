"""Evaluation metrics for segmentation (Dice, accuracy)."""

import torch
import torch.nn.functional as F


def calculate_dice(pred, target, n_classes):
    """pred: (B, C, H, W) logits or probs; target: (B, H, W) class indices."""
    pred = pred.argmax(dim=1)
    pred = F.one_hot(pred, n_classes).permute(0, 3, 1, 2).float()
    target = F.one_hot(target, n_classes).permute(0, 3, 1, 2).float()
    inter = 2 * (pred * target).sum(dim=(2, 3))
    sets_sum = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    sets_sum = torch.where(sets_sum == 0, inter, sets_sum)
    dice = (inter + 1e-8) / (sets_sum + 1e-8)
    return dice.mean().item()


def _per_class_dice(pred, target, n_classes):
    pred = pred.argmax(dim=1)
    pred = F.one_hot(pred, n_classes).permute(0, 3, 1, 2).float()
    target = F.one_hot(target, n_classes).permute(0, 3, 1, 2).float()
    inter = (pred * target).sum(dim=(0, 2, 3))
    pred_sum = pred.sum(dim=(0, 2, 3))
    target_sum = target.sum(dim=(0, 2, 3))
    denom = pred_sum + target_sum
    dice = (2 * inter + 1e-8) / (denom + 1e-8)
    support = target_sum.float()
    return dice, support, denom.float()


def calculate_dice_weighted(pred, target, n_classes):
    dice, support, _ = _per_class_dice(pred, target, n_classes)
    valid = support > 0
    if not valid.any():
        return 0.0
    dice = dice.cpu().numpy()
    support = support.cpu().numpy()
    valid = valid.cpu().numpy()
    w = support[valid]
    d = dice[valid]
    return float((d * w).sum() / w.sum())


def calculate_accuracy_simple(pred, target, n_classes):
    pred = pred.argmax(dim=1)
    correct = (pred == target).float()
    return correct.mean().item()
