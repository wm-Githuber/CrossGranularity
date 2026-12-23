import numpy as np
import torch


class BinarySegMetrics(object):
    def __init__(self):
        self.clear()

    def clear(self):
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0

    def update(self, logits, mask, threshold=0.5):
        if isinstance(logits, np.ndarray):
            pred = torch.from_numpy(logits) >= threshold
        else:
            pred = torch.sigmoid(logits.detach().cpu()) >= threshold
        gt = torch.as_tensor(mask).detach().cpu() >= 0.5
        self.tp += int((pred & gt).sum().item())
        self.fp += int((pred & ~gt).sum().item())
        self.fn += int((~pred & gt).sum().item())
        self.tn += int((~pred & ~gt).sum().item())

    def compute(self):
        eps = 1e-8
        precision = self.tp / (self.tp + self.fp + eps)
        recall = self.tp / (self.tp + self.fn + eps)
        f1 = 2.0 * precision * recall / (precision + recall + eps)
        iou = self.tp / (self.tp + self.fp + self.fn + eps)
        acc = (self.tp + self.tn) / (self.tp + self.fp + self.fn + self.tn + eps)
        return {"precision": precision, "recall": recall, "f1": f1, "iou": iou, "acc": acc}


class ConfuseMatrixMeter(object):
    def __init__(self, n_class=2):
        self.n_class = n_class
        self.clear()

    def clear(self):
        self.confusion_matrix = np.zeros((self.n_class, self.n_class))

    def update_cm(self, pr, gt, weight=1):
        self.confusion_matrix += get_confuse_matrix(self.n_class, gt, pr) * weight
        return self.get_scores()["F1"]

    def get_scores(self):
        return cm2score(self.confusion_matrix)


def cm2score(confusion_matrix):
    hist = confusion_matrix
    tpdiag = np.diag(hist)
    tp = tpdiag[1]
    sum_a1 = hist.sum(axis=1)
    tpfn = sum_a1[1]
    sum_a0 = hist.sum(axis=0)
    tpfp = sum_a0[1]
    eps = np.finfo(np.float32).eps
    acc = tpdiag.sum() / (hist.sum() + eps)
    recall = tp / (tpfn + eps)
    precision = tp / (tpfp + eps)
    f1 = 2 * ((recall * precision) / (recall + precision + eps))
    iou = tpdiag[1] / (hist.sum() - tpdiag[0] + eps)
    return {"acc": acc, "iou": iou, "F1": f1, "precision": precision, "recall": recall}


def get_confuse_matrix(num_classes, label_gts, label_preds):
    def __fast_hist(label_gt, label_pred):
        mask = (label_gt >= 0) & (label_gt < num_classes)
        hist = np.bincount(
            num_classes * label_gt[mask].astype(int) + label_pred[mask].astype(int),
            minlength=num_classes**2,
        )
        return hist.reshape(num_classes, num_classes)

    confusion_matrix = np.zeros((num_classes, num_classes))
    for lt, lp in zip(label_gts, label_preds):
        confusion_matrix += __fast_hist(lt.flatten(), lp.flatten())
    return confusion_matrix
