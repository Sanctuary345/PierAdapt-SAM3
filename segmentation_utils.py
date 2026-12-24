import numpy as np
import torch
import torch.nn.functional as F


NUM_CLASSES = 4
IGNORE_INDEX = 255
CLASS_NAMES = (
    "Background",
    "Crack",
    "Exposed rebar",
    "Spalling",
)


def _prepare_target(logits, target, num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX):
    if target.ndim == 4 and target.shape[1] == 1:
        target = target.squeeze(1)
    if target.ndim != 3:
        raise ValueError(f"Expected target [B,H,W], got {tuple(target.shape)}")
    if logits.ndim != 4:
        raise ValueError(f"Expected logits [B,C,H,W], got {tuple(logits.shape)}")
    if logits.shape[0] != target.shape[0] or logits.shape[2:] != target.shape[1:]:
        raise ValueError(
            f"Logit/target shapes do not align: {tuple(logits.shape)} vs "
            f"{tuple(target.shape)}"
        )
    if logits.shape[1] != num_classes:
        raise ValueError(
            f"Expected {num_classes} output channels, got {logits.shape[1]}"
        )

    target = target.long()
    valid = target != ignore_index
    invalid = valid & ((target < 0) | (target >= num_classes))
    if invalid.any():
        values = torch.unique(target[invalid]).detach().cpu().tolist()
        raise ValueError(f"Mask contains invalid class IDs: {values}")
    return target, valid


def sigmoid_focal_loss(
    logits,
    target,
    gamma=2.0,
    alpha=0.25,
    num_classes=NUM_CLASSES,
    ignore_index=IGNORE_INDEX,
):
    """MMSeg-compatible sigmoid focal loss for class-index masks."""
    target, valid = _prepare_target(logits, target, num_classes, ignore_index)
    safe_target = torch.where(valid, target, torch.zeros_like(target))
    one_hot = F.one_hot(safe_target, num_classes=num_classes).movedim(-1, 1)
    one_hot = one_hot.to(dtype=logits.dtype)

    probabilities = logits.sigmoid()
    one_minus_pt = (
        (1.0 - probabilities) * one_hot
        + probabilities * (1.0 - one_hot)
    )
    alpha_factor = alpha * one_hot + (1.0 - alpha) * (1.0 - one_hot)
    loss = F.binary_cross_entropy_with_logits(
        logits, one_hot, reduction="none"
    )
    loss = loss * alpha_factor * one_minus_pt.pow(gamma)
    loss = loss * valid.unsqueeze(1).to(dtype=loss.dtype)
    return loss.mean()


def _lovasz_grad(gt_sorted):
    num_pixels = gt_sorted.numel()
    positives = gt_sorted.sum()
    intersection = positives - gt_sorted.float().cumsum(0)
    union = positives + (1.0 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if num_pixels > 1:
        jaccard = torch.cat(
            (jaccard[:1], jaccard[1:num_pixels] - jaccard[:-1])
        )
    return jaccard


def lovasz_softmax_loss(
    logits,
    target,
    classes="present",
    num_classes=NUM_CLASSES,
    ignore_index=IGNORE_INDEX,
):
    """MMSeg-compatible multi-class Lovasz-Softmax, per_image=False."""
    target, valid = _prepare_target(logits, target, num_classes, ignore_index)
    probabilities = F.softmax(logits, dim=1)
    probabilities = probabilities.permute(0, 2, 3, 1).reshape(-1, num_classes)
    labels = target.reshape(-1)
    valid = valid.reshape(-1)
    probabilities = probabilities[valid]
    labels = labels[valid]

    if probabilities.numel() == 0:
        return logits.sum() * 0.0

    losses = []
    for class_id in range(num_classes):
        foreground = (labels == class_id).to(dtype=probabilities.dtype)
        if classes == "present" and foreground.sum() == 0:
            continue
        errors = (foreground - probabilities[:, class_id]).abs()
        errors_sorted, permutation = torch.sort(errors, descending=True)
        foreground_sorted = foreground[permutation]
        losses.append(torch.dot(errors_sorted, _lovasz_grad(foreground_sorted)))

    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def segmentation_loss(logits, target):
    focal = sigmoid_focal_loss(logits, target)
    lovasz = lovasz_softmax_loss(logits, target)
    return focal + lovasz, focal, lovasz


def update_confusion_matrix(
    confusion_matrix,
    predictions,
    targets,
    num_classes=NUM_CLASSES,
    ignore_index=IGNORE_INDEX,
):
    predictions = predictions.long()
    targets = targets.long()
    valid = (
        (targets != ignore_index)
        & (targets >= 0)
        & (targets < num_classes)
    )
    if not valid.any():
        return confusion_matrix
    indices = num_classes * targets[valid] + predictions[valid]
    batch_matrix = torch.bincount(
        indices, minlength=num_classes * num_classes
    ).reshape(num_classes, num_classes)
    confusion_matrix += batch_matrix.to(confusion_matrix.device)
    return confusion_matrix


def metrics_from_confusion(confusion_matrix):
    matrix = confusion_matrix.to(dtype=torch.float64)
    true_positive = torch.diag(matrix)
    gt_pixels = matrix.sum(dim=1)
    pred_pixels = matrix.sum(dim=0)
    union = gt_pixels + pred_pixels - true_positive

    iou = true_positive / union.clamp_min(1.0)
    dice = 2.0 * true_positive / (gt_pixels + pred_pixels).clamp_min(1.0)
    class_acc = true_positive / gt_pixels.clamp_min(1.0)
    pixel_acc = (true_positive.sum() / matrix.sum().clamp_min(1.0)).item()

    present = union > 0
    foreground_present = present[1:]
    all_miou = iou[present].mean().item() if present.any() else float("nan")
    all_mdice = dice[present].mean().item() if present.any() else float("nan")
    fg_miou = (
        iou[1:][foreground_present].mean().item()
        if foreground_present.any()
        else float("nan")
    )
    fg_mdice = (
        dice[1:][foreground_present].mean().item()
        if foreground_present.any()
        else float("nan")
    )
    return {
        "iou": iou.cpu().numpy(),
        "dice": dice.cpu().numpy(),
        "class_acc": class_acc.cpu().numpy(),
        "gt_pixels": gt_pixels.cpu().numpy(),
        "all_miou": all_miou,
        "fg_miou": fg_miou,
        "all_mdice": all_mdice,
        "fg_mdice": fg_mdice,
        "pixel_acc": pixel_acc,
    }


def format_metrics(metrics, include_loss=True):
    lines = []
    if include_loss and "val_loss" in metrics:
        lines.append(f"Validation Loss: {metrics['val_loss']:.6f}")
    lines.append("-" * 78)
    for class_id, class_name in enumerate(CLASS_NAMES):
        lines.append(
            f"{class_name:<18} | IoU: {metrics['iou'][class_id]:.4f} | "
            f"Dice: {metrics['dice'][class_id]:.4f} | "
            f"Acc: {metrics['class_acc'][class_id]:.4f} | "
            f"GT pixels: {int(metrics['gt_pixels'][class_id])}"
        )
    lines.extend(
        [
            "-" * 78,
            f"All-class mIoU:   {metrics['all_miou']:.4f}",
            f"Foreground mIoU:  {metrics['fg_miou']:.4f}",
            f"All-class mDice:  {metrics['all_mdice']:.4f}",
            f"Foreground mDice: {metrics['fg_mdice']:.4f}",
            f"Pixel Accuracy:   {metrics['pixel_acc']:.4f}",
        ]
    )
    return "\n".join(lines)


def metrics_to_serializable(metrics):
    serializable = {}
    for key, value in metrics.items():
        if isinstance(value, np.ndarray):
            serializable[key] = value.tolist()
        elif isinstance(value, np.generic):
            serializable[key] = value.item()
        else:
            serializable[key] = value
    return serializable
