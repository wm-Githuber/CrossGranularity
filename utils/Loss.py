from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LossWeights:
    lambda_pix: float = 1.0
    lambda_img: float = 0.5
    lambda_cg: float = 0.5
    lambda_aux: float = 0.3
    pooling: str = "gap_gmp"
    pool_alpha: float = 0.7


class BCEDiceLoss(nn.Module):
    def __init__(self, alpha=1.0, beta=1.0, smooth=1e-6):
        super(BCEDiceLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
        self.BCE = nn.BCEWithLogitsLoss()

    def forward(self, pred, gt):
        bce_loss = self.BCE(pred, gt)
        pred_prob = torch.sigmoid(pred)
        pred_flat = pred_prob.contiguous().view(-1)
        gt_flat = gt.contiguous().view(-1)
        intersection = (pred_flat * gt_flat).sum()
        dice = (2.0 * intersection + self.smooth) / (
            pred_flat.sum() + gt_flat.sum() + self.smooth
        )
        dice_loss = 1.0 - dice
        return self.alpha * bce_loss + self.beta * dice_loss


def pooled_change_probability(seg_logits, pooling="gap_gmp", alpha=0.7):
    prob = torch.sigmoid(seg_logits)
    gap = prob.mean(dim=(1, 2, 3))
    gmp = prob.amax(dim=(1, 2, 3))
    if pooling == "gap":
        return gap
    if pooling == "gmp":
        return gmp
    if pooling == "gap_gmp":
        return alpha * gmp + (1.0 - alpha) * gap
    raise ValueError("Unsupported pooling mode: {}".format(pooling))


def compute_training_loss(outputs, batch, method, weights):
    seg_logits = outputs["seg_logits"]
    cls_logits = outputs["cls_logits"]
    mask = batch["mask"]
    image_label = batch["image_label"]
    has_pixel_label = batch["has_pixel_label"]

    loss_list = []
    logs = {}
    seg_criterion = BCEDiceLoss()

    if method in ["pixel_sup", "mixed", "pooling", "cgs"] and has_pixel_label.any():
        pix_idx = has_pixel_label
        loss_seg = seg_criterion(seg_logits[pix_idx], mask[pix_idx])
        loss_list.append(weights.lambda_pix * loss_seg)
        logs["loss_seg"] = float(loss_seg.detach().cpu())

        if "aux_logits" in outputs and outputs["aux_logits"]:
            aux_losses = []
            for aux_logits in outputs["aux_logits"]:
                aux_losses.append(seg_criterion(aux_logits[pix_idx], mask[pix_idx]))
            loss_aux = sum(aux_losses) / len(aux_losses)
            loss_list.append(weights.lambda_aux * loss_aux)
            logs["loss_aux"] = float(loss_aux.detach().cpu())

    if method in ["mixed", "cgs"]:
        loss_img = F.binary_cross_entropy_with_logits(cls_logits, image_label)
        loss_list.append(weights.lambda_img * loss_img)
        logs["loss_img"] = float(loss_img.detach().cpu())

    if method in ["pooling", "cgs"]:
        pooled = pooled_change_probability(seg_logits, weights.pooling, weights.pool_alpha)
        pooled = pooled.clamp(min=1e-6, max=1.0 - 1e-6)
        loss_cg = F.binary_cross_entropy(pooled, image_label)
        loss_list.append(weights.lambda_cg * loss_cg)
        logs["loss_cg"] = float(loss_cg.detach().cpu())

    if len(loss_list) == 0:
        return None, logs

    loss = sum(loss_list)
    logs["loss"] = float(loss.detach().cpu())
    return loss, logs
