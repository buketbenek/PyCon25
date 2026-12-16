import torch, numpy as np
from torch.nn import functional as F


class Metrics:
    """Computes evaluation metrics for semantic segmentation,
    including Pixel Accuracy, mIoU and loss."""

    def __init__(self, pred, gt, loss_fn, eps=1e-10, n_cls=10):
        # Convert raw predictions to class labels using softmax and argmax
        self.pred = torch.argmax(F.softmax(pred, dim=1), dim=1)
        # Convert one-hot ground truth to class labels
        self.gt = torch.amax(gt, dim=1)
        # Store loss function, epsilon for numerical stability, number of classes and raw predictions
        self.loss_fn, self.eps, self.n_cls, self.pred_ = loss_fn, eps, n_cls, pred

    def to_contiguous(self, inp):
        """Helper method to flatten input tensors"""
        return inp.contiguous().view(-1)

    def PA(self):
        """Computes the Pixel Accuracy between predicted and ground truth labels"""
        with torch.no_grad():
            match = torch.eq(self.pred, self.gt).int()

        return float(match.sum()) / float(match.numel())

    def mIoU(self):
        """Computes the mean Intersection over Union (IoU) for each class"""
        with torch.no_grad():
            pred, gt = self.to_contiguous(self.pred), self.to_contiguous(self.gt)

            iou_per_class = []

            for c in range(self.n_cls):

                match_pred = pred == c
                match_gt = gt == c

                if match_gt.long().sum().item() == 0:
                    iou_per_class.append(np.nan)

                else:

                    intersect = (
                        torch.logical_and(match_pred, match_gt).sum().float().item()
                    )
                    union = torch.logical_or(match_pred, match_gt).sum().float().item()

                    iou = (intersect + self.eps) / (union + self.eps)
                    iou_per_class.append(iou)

            return np.nanmean(iou_per_class)  # Ignoring NaNs

    def loss(self):
        """Loss function : Cross Entropy Loss"""
        self.gt = self.gt.to(torch.long)
        return self.loss_fn(self.pred_, self.gt)

    def log_metrics(self):
        return {
            "Pixel Accuracy": float(self.PA()),
            "mIoU": float(self.mIoU()),
            "Loss": float(self.loss().item()),
        }
