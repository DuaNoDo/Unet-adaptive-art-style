import torch
from torch import Tensor


def dice_coeff(input: Tensor, target: Tensor, reduce_batch_first: bool = False, epsilon: float = 1e-6):
    # Average of Dice coefficient for all batches, or for a single mask
    assert input.size() == target.size()
    assert input.dim() == 3 or not reduce_batch_first

    sum_dim = (-1, -2) if input.dim() == 2 or not reduce_batch_first else (-1, -2, -3)

    inter = 2 * (input * target).sum(dim=sum_dim)
    sets_sum = input.sum(dim=sum_dim) + target.sum(dim=sum_dim)
    sets_sum = torch.where(sets_sum == 0, inter, sets_sum)

    dice = (inter + epsilon) / (sets_sum + epsilon)
    return dice.mean()


def multiclass_dice_coeff(input: Tensor, target: Tensor, reduce_batch_first: bool = False, epsilon: float = 1e-6):
    # Average of Dice coefficient for all classes
    return dice_coeff(input.flatten(0, 1), target.flatten(0, 1), reduce_batch_first, epsilon)


def dice_loss(input: Tensor, target: Tensor, multiclass: bool = False):
    # Dice loss (objective to minimize) between 0 and 1
    fn = multiclass_dice_coeff if multiclass else dice_coeff
    return 1 - fn(input, target, reduce_batch_first=True)


def dice_loss_macro(input: Tensor, target: Tensor, epsilon: float = 1e-6):
    """Macro Dice loss: per-class Dice over batch and spatial, then mean of (1 - Dice_c).
    Gives equal weight to each class. input/target: [B, C, H, W].
    """
    assert input.dim() == 4 and target.dim() == 4
    C = input.size(1)
    losses = []
    for c in range(C):
        pred_c = input[:, c].contiguous().view(-1)
        tgt_c = target[:, c].contiguous().view(-1)
        inter = 2 * (pred_c * tgt_c).sum()
        union = pred_c.sum() + tgt_c.sum()
        union = torch.where(union == 0, inter, union)
        dice_c = (inter + epsilon) / (union + epsilon)
        losses.append(1 - dice_c)
    return torch.stack(losses).mean()

