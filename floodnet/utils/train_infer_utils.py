import os
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from torchvision import transforms as tfs
from tqdm import tqdm

from utils.metrics import Metrics


class Trainer:
    """Handles distributed training, validation, early stopping
    and inference for semantic segmentation models.
    """

    def __init__(
        self,
        model_arch,
        loss_fn,
        optimizer_class,
        batch_size: int,
        lr: float,
        n_cls: int,
        tr_dl,
        val_dl,
        train_sampler,
        val_sampler,
        save_model,
        visualise,
        patience=3,
        min_delta=1e-4,
        save_best_path=None,
    ):
        # Get the local rank of the process
        self.local_rank = int(os.environ["LOCAL_RANK"])
        # Get the global rank of the process across all nodes
        self.global_rank = int(os.environ["RANK"])

        self.n_cls = n_cls
        self.train_sampler, self.val_sampler = train_sampler, val_sampler
        self.tr_dl, self.val_dl = tr_dl, val_dl
        self.batch_size = batch_size
        self.lr = lr
        self.save_model = save_model
        self.visualise = visualise
        self.patience = patience
        self.min_delta = min_delta
        self.save_best_path = "saved_models"
        os.makedirs(self.save_best_path, exist_ok=True)

        # Define and move model to GPU
        self.model = model_arch(classes=n_cls).to(self.local_rank)

        # Wrap the model with DDP
        self.model = DDP(self.model, device_ids=[self.local_rank])

        # Define loss and optimizer
        self.loss_fn = loss_fn
        self.optimizer = optimizer_class(self.model.parameters(), lr=lr)

    def _log_train_valid_metrics(self, metrics_list, stage: str, epoch):
        """Calculates and prints the average training or validation metrics
        for a given epoch.
        """
        keys = metrics_list[0].keys()
        avg_metrics = {}
        for k in keys:
            values = [m[k] for m in metrics_list]
            avg_metrics[k] = float(np.mean(values))

        if self.global_rank == 0:
            print(f"  {stage} Metrics (Epoch {epoch}):")
            for k, v in avg_metrics.items():
                print(f"    {k}: {v:.4f}")

    def _early_stopping(self, val_loss, epoch, best_loss, epochs_without_improvement):
        """Checks validation loss improvement for early stopping
        and saves the best model if criteria are met.
        """
        stop = False

        if best_loss - val_loss > self.min_delta:
            if self.global_rank == 0:
                print(
                    f"Validation loss improved from {best_loss:.4f} to {val_loss:.4f}"
                )
            best_loss = val_loss
            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1
            if self.global_rank == 0:
                print(f"No improvement for {epochs_without_improvement} epochs.")

            if epochs_without_improvement >= self.patience:
                stop = True
                if self.global_rank == 0:
                    print(f"Early stopping at epoch {epoch + 1}.")
                    if self.save_model and self.save_best_path:
                        print("Saving the best model after convergence...")
                        model_file = os.path.join(self.save_best_path, "best_model.pt")
                        torch.save(self.model.module.state_dict(), model_file)

        return best_loss, epochs_without_improvement, stop

    def _tn_2_np(self, t):
        """Reverse the normalization process and
        convert a PyTorch tensor to a NumPy array
        """
        invTrans = tfs.Compose(
            [
                tfs.Normalize(
                    mean=[0.0, 0.0, 0.0], std=[1 / 0.229, 1 / 0.224, 1 / 0.225]
                ),
                tfs.Normalize(mean=[-0.485, -0.456, -0.406], std=[1.0, 1.0, 1.0]),
            ]
        )

        rgb = True if len(t) == 3 else False

        return (
            (invTrans(t) * 255).detach().cpu().permute(1, 2, 0).numpy().astype(np.uint8)
            if rgb
            else (t * 255).detach().cpu().numpy().astype(np.uint8)
        )

    def _plot(self, rows, cols, count, im, gt=None, title="Original Image"):
        """Plots an image (and optionally its ground truth) in a specified subplot position."""
        plt.subplot(rows, cols, count)
        plt.imshow(
            self._tn_2_np(im.squeeze(0).float()) if gt else self._tn_2_np(im.squeeze(0))
        )
        plt.axis("off")
        plt.title(title)
        return count + 1

    def train_valid(self, total_epochs: int):
        """Runs the training and validation loops for a given number of epochs
        with distributed synchronization and early stopping.
        """
        # Initialize lists to store metrics over epochs
        tr_len, val_len = len(self.tr_dl), len(self.val_dl)
        best_loss = float("inf")
        epochs_without_improvement = 0

        if self.global_rank == 0:
            print("Start training process...")

        for epoch in range(1, total_epochs + 1):
            # Set epoch for distributed sampler to shuffle data differently each epoch
            self.train_sampler.set_epoch(epoch)
            self.val_sampler.set_epoch(epoch)

            # TRAIN
            self.model.train()
            tr_loss_epoch = 0.0
            tr_metrics_list = []

            if self.global_rank == 0:
                print(f"Epoch {epoch} train process is started...")
            for ims, gts in tqdm(self.tr_dl, desc=f"Training Epoch {epoch}"):
                ims, gts = ims.to(self.local_rank), gts.to(self.local_rank)

                self.optimizer.zero_grad()  # Zero grads BEFORE forward for safety
                preds = self.model(ims)

                metrics = Metrics(preds, gts, self.loss_fn, n_cls=self.n_cls)
                loss_ = metrics.loss()

                loss_.backward()
                self.optimizer.step()

                tr_loss_epoch += loss_.item()
                tr_metrics_list.append(metrics.log_metrics())

            # VALID
            self.model.eval()
            val_loss_epoch = 0.0
            val_metrics_list = []

            if self.global_rank == 0:
                print(f"Epoch {epoch} validation process is started...")
            with torch.no_grad():
                for ims, gts in tqdm(self.val_dl, desc=f"Validation Epoch {epoch}"):
                    ims, gts = ims.to(self.local_rank), gts.to(self.local_rank)

                    preds = self.model(ims)
                    metrics = Metrics(preds, gts, self.loss_fn, n_cls=self.n_cls)

                    val_loss_epoch += metrics.loss().item()
                    val_metrics_list.append(metrics.log_metrics())

            # Compute local average loss
            tr_loss_tensor = torch.tensor(
                tr_loss_epoch / tr_len, device=self.local_rank
            )
            val_loss_tensor = torch.tensor(
                val_loss_epoch / val_len, device=self.local_rank
            )

            # Synchronise metrics across all processes
            dist.all_reduce(tr_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_loss_tensor, op=dist.ReduceOp.SUM)

            # Get average across GPUs
            tr_loss_tensor /= dist.get_world_size()
            val_loss_tensor /= dist.get_world_size()

            # Log and Print Metrics
            if self.global_rank == 0:
                print(f"\nEpoch {epoch} Summary:")
                print(f"  Avg Train Loss: {tr_loss_tensor.item():.4f}")
                print(f"  Avg Val Loss:   {val_loss_tensor.item():.4f}")
                self._log_train_valid_metrics(tr_metrics_list, "Train", epoch)
                self._log_train_valid_metrics(val_metrics_list, "Validation", epoch)

            # Early Stopping
            best_loss, epochs_without_improvement, stop = self._early_stopping(
                val_loss_tensor.item(), epoch, best_loss, epochs_without_improvement
            )

            if stop:
                break

    def inference(self, test_dl):
        """Performs model inference on the test dataset, computes evaluation metrics
        and optionally visualizes predictions.
        """
        self.model.eval()

        ims, gts, preds = [], [], []
        total_iou = 0.0
        total_pa = 0.0
        infer_steps = 0

        with torch.no_grad():
            for im, gt in tqdm(test_dl, desc="Inference"):
                im, gt = im.to(self.local_rank), gt.to(self.local_rank)
                pred = self.model(im)
                pred_class = torch.argmax(pred, dim=1)

                ims.append(im.cpu())
                gts.append(gt.cpu())
                preds.append(pred_class.cpu())

                metrics = Metrics(pred, gt, self.loss_fn, n_cls=self.n_cls)
                total_iou += metrics.mIoU()
                total_pa += metrics.PA()

                infer_steps += 1

        # Log metrics
        avg_iou = total_iou / infer_steps
        avg_pa = total_pa / infer_steps
        print(f"\nInference Metrics (on {infer_steps} images):")
        print(f"  Pixel Accuracy (PA): {avg_pa:.4f}")
        print(f"  Mean IoU (mIoU):     {avg_iou:.4f}")

        if self.visualise:
            # If visualization is enabled, display a grid of sample images
            # along with their ground truth and predicted masks and save as predictions
            n_ims = 15
            cols = n_ims // 3
            rows = n_ims // cols
            count = 1
            # Select the first batch to visualize
            ims = ims[0]
            gts = gts[0]
            preds = preds[0]

            plt.figure(figsize=(12, 10))
            for idx, (im, gt, pred) in enumerate(zip(ims, gts, preds)):
                if idx == cols:
                    break
                im = im.permute(0, 2, 1)
                gt = torch.amax(gt, dim=0)
                gt = gt.permute(1, 0)
                pred = pred.permute(1, 0)

                # First plot
                count = self._plot(cols, rows, count, im)
                # Second plot
                count = self._plot(
                    cols, rows, count, im=gt, gt=True, title="Ground Truth"
                )
                # Third plot
                count = self._plot(cols, rows, count, im=pred, title="Predicted Mask")

            plt.savefig("predictions")

            return ims, gts, preds
