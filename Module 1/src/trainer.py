"""
UrbanEye Module 1 — Training Pipeline
======================================
Trains VPDetectionModel (CLIP + MLP heads) on Lahore labeled data.
Also supports VLM QLoRA fine-tuning (see VLMTrainer at bottom).
"""

import os
import json
import logging
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score

from model import VPDetectionModel, VPMultiTaskLoss
from vp_categories import VP_CATEGORIES

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  Metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(
    all_labels: np.ndarray,     # [N, 11]
    all_probs: np.ndarray,      # [N, 11]
    all_severity_pred: np.ndarray,   # [N]
    all_severity_true: np.ndarray,   # [N]
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute all VP detection metrics."""
    preds = (all_probs >= threshold).astype(int)

    # Per-category metrics
    per_cat_f1 = f1_score(all_labels, preds, average=None, zero_division=0)
    per_cat_ap = []
    for i in range(all_labels.shape[1]):
        if all_labels[:, i].sum() > 0:
            per_cat_ap.append(average_precision_score(all_labels[:, i], all_probs[:, i]))
        else:
            per_cat_ap.append(0.0)

    # Aggregate
    macro_f1 = f1_score(all_labels, preds, average="macro", zero_division=0)
    micro_f1 = f1_score(all_labels, preds, average="micro", zero_division=0)
    mean_ap = np.mean(per_cat_ap)

    # Severity metrics (denormalize: * 9 + 1)
    sev_pred_denorm = all_severity_pred * 9.0 + 1.0
    sev_true_denorm = all_severity_true * 9.0 + 1.0
    sev_mae = np.mean(np.abs(sev_pred_denorm - sev_true_denorm))
    sev_rmse = np.sqrt(np.mean((sev_pred_denorm - sev_true_denorm) ** 2))

    metrics = {
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "mean_ap": mean_ap,
        "severity_mae": sev_mae,
        "severity_rmse": sev_rmse,
    }
    for i, cat in enumerate(VP_CATEGORIES):
        metrics[f"f1_{cat}"] = per_cat_f1[i]
        metrics[f"ap_{cat}"] = per_cat_ap[i]

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
#  Trainer
# ─────────────────────────────────────────────────────────────────────────────

class VPDetectionTrainer:
    """
    Trainer for CLIP + MLP heads on Lahore VP labeled data.
    Handles:
      - Training loop with gradient accumulation
      - Validation with early stopping
      - Checkpoint saving/loading
      - Metric logging
    """

    def __init__(
        self,
        model: VPDetectionModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: dict,
        output_dir: str = "outputs/module1/",
        checkpoint_dir: str = "checkpoints/module1/",
        device: Optional[str] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)

        # Compute class-frequency weights for BCE (imbalance correction)
        pos_weights = self._compute_pos_weights(train_loader)
        self.criterion = VPMultiTaskLoss(
            bce_weight=cfg.get("bce_weight", 1.0),
            mse_weight=cfg.get("mse_weight", 0.5),
            pos_weights=pos_weights.to(self.device),
        )

        # Only optimize the heads — CLIP is frozen
        self.optimizer = AdamW(
            self.model.heads.parameters(),
            lr=cfg.get("learning_rate", 2e-4),
            weight_decay=cfg.get("weight_decay", 0.01),
        )

        total_steps = len(train_loader) * cfg.get("epochs", 30)
        warmup_steps = int(total_steps * cfg.get("warmup_ratio", 0.1))

        warmup_scheduler = LinearLR(
            self.optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps
        )
        cosine_scheduler = CosineAnnealingLR(
            self.optimizer, T_max=total_steps - warmup_steps, eta_min=1e-6
        )
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_steps],
        )

        self.scaler = torch.cuda.amp.GradScaler(enabled=cfg.get("fp16", True))
        self.grad_accum = cfg.get("gradient_accumulation_steps", 4)
        self.best_val_metric = -float("inf")
        self.patience = cfg.get("early_stopping_patience", 10)
        self.patience_counter = 0
        self.history: Dict = {"train": [], "val": []}

    def _compute_pos_weights(self, loader: DataLoader) -> torch.Tensor:
        """Compute BCE positive weights from training label frequency."""
        label_sum = torch.zeros(len(VP_CATEGORIES))
        total = 0
        for batch in loader:
            label_sum += batch["vp_labels"].sum(dim=0)
            total += batch["vp_labels"].shape[0]
            if total >= 500:   # sample enough batches
                break
        # pos_weight = (N - pos) / pos   (standard for imbalanced BCE)
        pos_weight = (total - label_sum).clamp(min=1) / label_sum.clamp(min=1)
        return pos_weight.clamp(max=10.0)   # cap extreme weights

    # ── Training ────────────────────────────────────────────────────────────

    def train(self, epochs: Optional[int] = None) -> Dict:
        epochs = epochs or self.cfg.get("epochs", 30)
        logger.info(f"Starting training for {epochs} epochs on {self.device}")

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_metrics = self._train_epoch(epoch)
            val_metrics = self._val_epoch(epoch)

            self.history["train"].append(train_metrics)
            self.history["val"].append(val_metrics)

            elapsed = time.time() - t0
            logger.info(
                f"Epoch {epoch:03d}/{epochs} | "
                f"loss={train_metrics['loss']:.4f} | "
                f"val_macro_f1={val_metrics['macro_f1']:.4f} | "
                f"val_sev_mae={val_metrics['severity_mae']:.3f} | "
                f"time={elapsed:.1f}s"
            )

            # Save best checkpoint
            primary_metric = val_metrics["macro_f1"]
            if primary_metric > self.best_val_metric:
                self.best_val_metric = primary_metric
                self.patience_counter = 0
                self._save_checkpoint(epoch, val_metrics, is_best=True)
                logger.info(f"  ✓ New best val macro_f1: {primary_metric:.4f}")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break

        # Save training history
        history_path = self.output_dir / "training_history.json"
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)

        return self.history

    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        self.model.clip.eval()   # keep CLIP frozen in eval mode

        total_loss = total_bce = total_mse = 0.0
        n_batches = 0
        self.optimizer.zero_grad()

        for step, batch in enumerate(self.train_loader):
            pixel_values = batch["image_tensor"].to(self.device)
            vp_labels    = batch["vp_labels"].to(self.device)
            severity_true = batch["severity"].to(self.device)

            with torch.cuda.amp.autocast(enabled=self.cfg.get("fp16", True)):
                out = self.model(pixel_values)
                losses = self.criterion(
                    vp_logits=out["vp_logits"],
                    vp_labels=vp_labels,
                    severity_pred=out["severity"],
                    severity_true=severity_true,
                )
                loss = losses["total"] / self.grad_accum

            self.scaler.scale(loss).backward()

            if (step + 1) % self.grad_accum == 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(
                    self.model.heads.parameters(),
                    self.cfg.get("max_grad_norm", 1.0)
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()
                self.optimizer.zero_grad()

            total_loss += losses["total"].item()
            total_bce  += losses["bce"].item()
            total_mse  += losses["mse"].item()
            n_batches  += 1

        return {
            "loss": total_loss / n_batches,
            "bce_loss": total_bce / n_batches,
            "mse_loss": total_mse / n_batches,
        }

    def _val_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.eval()
        all_labels, all_probs, all_sev_pred, all_sev_true = [], [], [], []
        total_loss = 0.0
        n_batches = 0

        with torch.no_grad():
            for batch in self.val_loader:
                pixel_values  = batch["image_tensor"].to(self.device)
                vp_labels     = batch["vp_labels"].to(self.device)
                severity_true = batch["severity"].to(self.device)

                with torch.cuda.amp.autocast(enabled=self.cfg.get("fp16", True)):
                    out = self.model(pixel_values)
                    losses = self.criterion(
                        vp_logits=out["vp_logits"],
                        vp_labels=vp_labels,
                        severity_pred=out["severity"],
                        severity_true=severity_true,
                    )

                probs = torch.sigmoid(out["vp_logits"]).cpu().numpy()
                all_labels.append(vp_labels.cpu().numpy())
                all_probs.append(probs)
                all_sev_pred.append(out["severity"].cpu().numpy())
                all_sev_true.append(severity_true.cpu().numpy())
                total_loss += losses["total"].item()
                n_batches += 1

        all_labels   = np.concatenate(all_labels, axis=0)
        all_probs    = np.concatenate(all_probs, axis=0)
        all_sev_pred = np.concatenate(all_sev_pred, axis=0)
        all_sev_true = np.concatenate(all_sev_true, axis=0)

        metrics = compute_metrics(all_labels, all_probs, all_sev_pred, all_sev_true)
        metrics["val_loss"] = total_loss / n_batches
        return metrics

    def _save_checkpoint(self, epoch: int, metrics: Dict, is_best: bool = False):
        ckpt = {
            "epoch": epoch,
            "model_heads_state_dict": self.model.heads.state_dict(),
            "clip_projection_state_dict": self.model.clip.projection.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "metrics": metrics,
            "cfg": self.cfg,
        }
        path = self.checkpoint_dir / ("best_model.pt" if is_best else f"epoch_{epoch:03d}.pt")
        torch.save(ckpt, path)

    def load_best_checkpoint(self):
        path = self.checkpoint_dir / "best_model.pt"
        if not path.exists():
            raise FileNotFoundError(f"No checkpoint found at {path}")
        ckpt = torch.load(path, map_location=self.device)
        self.model.heads.load_state_dict(ckpt["model_heads_state_dict"])
        self.model.clip.projection.load_state_dict(ckpt["clip_projection_state_dict"])
        logger.info(f"Loaded best checkpoint from epoch {ckpt['epoch']}")
        return ckpt["metrics"]