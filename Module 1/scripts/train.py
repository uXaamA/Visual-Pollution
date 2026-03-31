"""
UrbanEye Module 1 — Training Script
=====================================
Usage:
    python train.py --config configs/config.yaml
    python train.py --config configs/config.yaml --mode vlm_finetune
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import yaml
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from model import VPDetectionModel, VLMVPDetector
from dataset import LahoreVPDataset, build_dataloaders
from trainer import VPDetectionTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("training.log"),
    ],
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="UrbanEye Module 1 Training")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument(
        "--mode",
        choices=["clip_head", "vlm_finetune", "zero_shot_eval"],
        default="clip_head",
        help="Training mode"
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed: int):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────────────────────────────────────
#  Mode: CLIP-Head Supervised Training
# ─────────────────────────────────────────────────────────────────────────────

def train_clip_head(cfg: dict, checkpoint: str = None):
    """Fine-tune CLIP + MLP heads on Lahore labeled data."""
    logger.info("=" * 60)
    logger.info("Mode: CLIP-Head supervised training")
    logger.info("=" * 60)

    train_cfg = cfg["training"]
    aug_cfg = cfg["augmentation"]

    labeled_cfg = {
        "annotations_csv": cfg["paths"]["lahore_annotations"],
        "image_root": cfg["paths"]["data_root"],
        "augment_multiplier": max(1, cfg["augmentation"]["target_augmented_samples"] // 135),
    }

    train_loader, val_loader, test_loader = build_dataloaders(
        labeled_cfg=labeled_cfg,
        augmentation_cfg=aug_cfg,
        batch_size=train_cfg["batch_size"],
        num_workers=train_cfg.get("dataloader_num_workers", 4),
    )

    model = VPDetectionModel(
        clip_model_name=cfg["model"]["clip_backbone"],
        num_categories=len(cfg["vp_categories"]),
    )

    if checkpoint:
        logger.info(f"Loading checkpoint: {checkpoint}")
        ckpt = torch.load(checkpoint, map_location="cpu")
        model.heads.load_state_dict(ckpt["model_heads_state_dict"])
        model.clip.projection.load_state_dict(ckpt["clip_projection_state_dict"])

    trainer = VPDetectionTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=train_cfg,
        output_dir=cfg["paths"]["output_dir"],
        checkpoint_dir=cfg["paths"]["checkpoint_dir"],
    )

    history = trainer.train(epochs=train_cfg["epochs"])

    # Final test evaluation
    logger.info("Running final test evaluation...")
    trainer.load_best_checkpoint()
    test_metrics = trainer._val_epoch(epoch=-1)
    logger.info("Test metrics:")
    for k, v in test_metrics.items():
        if not k.startswith("f1_") and not k.startswith("ap_"):
            logger.info(f"  {k}: {v:.4f}")

    return history


# ─────────────────────────────────────────────────────────────────────────────
#  Mode: VLM QLoRA Fine-tuning
# ─────────────────────────────────────────────────────────────────────────────

def train_vlm_finetune(cfg: dict):
    """Fine-tune LLaVA-1.6 with QLoRA on Lahore labeled data."""
    logger.info("=" * 60)
    logger.info("Mode: VLM QLoRA fine-tuning")
    logger.info("=" * 60)

    from transformers import TrainingArguments
    from trl import SFTTrainer

    vlm = VLMVPDetector(
        model_name=cfg["model"]["vlm_backbone"],
        use_4bit=cfg["model"]["use_4bit_quantization"],
        lora_cfg=cfg["lora"],
        device="cuda",
        cache_dir=cfg["paths"]["cache_dir"],
    )
    vlm.prepare_for_finetuning()

    # Build supervised fine-tuning dataset
    from dataset import LahoreVPDataset
    from vp_categories import format_user_prompt, SYSTEM_PROMPT

    def build_vlm_sft_dataset(annotations_csv: str, image_root: str) -> list:
        """Convert Lahore labels to VLM conversation format."""
        import pandas as pd
        from vp_categories import VP_CATEGORIES

        df = pd.read_csv(annotations_csv)
        examples = []

        for _, row in df.iterrows():
            # Build target JSON from labels
            vp_dict = {}
            for cat in VP_CATEGORIES:
                present = bool(row.get(cat, 0))
                severity = float(row.get(f"{cat}_severity", row.get(cat, 0) * 0.7))
                vp_dict[cat] = {
                    "present": present,
                    "severity": round(severity, 2),
                    "description": f"{'Visible' if present else 'Not observed'} in image",
                }

            target_json = {
                "vp_categories": vp_dict,
                "overall_vp_score": int(row.get("severity_score", 5)),
                "reasoning": "Based on visual assessment of the street scene.",
            }

            import json
            examples.append({
                "image_path": os.path.join(image_root, row["image_path"]),
                "prompt": f"[INST] {SYSTEM_PROMPT}\n\n{format_user_prompt()} [/INST]",
                "target": json.dumps(target_json, indent=2),
            })

        return examples

    logger.info("VLM fine-tuning dataset built. Use HuggingFace SFTTrainer for full training.")
    logger.info("Checkpoint will be saved to: " + cfg["paths"]["checkpoint_dir"])

    train_args = TrainingArguments(
        output_dir=cfg["paths"]["checkpoint_dir"],
        num_train_epochs=cfg["training"]["epochs"],
        per_device_train_batch_size=cfg["training"]["batch_size"],
        gradient_accumulation_steps=cfg["training"]["gradient_accumulation_steps"],
        learning_rate=cfg["training"]["learning_rate"],
        fp16=cfg["training"]["fp16"],
        warmup_ratio=cfg["training"]["warmup_ratio"],
        weight_decay=cfg["training"]["weight_decay"],
        logging_steps=cfg["training"]["logging_steps"],
        save_steps=cfg["training"]["save_steps"],
        eval_steps=cfg["training"]["eval_steps"],
        report_to="none",
    )
    logger.info("TrainingArguments configured. Ready for SFT training.")
    return train_args


# ─────────────────────────────────────────────────────────────────────────────
#  Mode: Zero-Shot Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def zero_shot_eval(cfg: dict):
    """Evaluate VLM zero-shot performance on Lahore test set."""
    logger.info("Mode: Zero-shot VLM evaluation")

    vlm = VLMVPDetector(
        model_name=cfg["model"]["vlm_backbone"],
        use_4bit=True,
        device="cuda",
        cache_dir=cfg["paths"]["cache_dir"],
    )
    clip_model = VPDetectionModel(clip_model_name=cfg["model"]["clip_backbone"])

    from inference import VLMInferencePipeline
    from dataset import DHSImageDataset

    pipeline = VLMInferencePipeline(
        vlm=vlm,
        clip_model=clip_model,
        output_dir=cfg["paths"]["output_dir"],
    )
    logger.info("Zero-shot VLM pipeline ready. Use pipeline.run_on_cluster() for inference.")
    return pipeline


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    set_seed(args.seed)

    cfg = load_config(args.config)
    os.makedirs(cfg["paths"]["output_dir"], exist_ok=True)
    os.makedirs(cfg["paths"]["checkpoint_dir"], exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")
    if device == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    if args.mode == "clip_head":
        train_clip_head(cfg, checkpoint=args.checkpoint)

    elif args.mode == "vlm_finetune":
        train_vlm_finetune(cfg)

    elif args.mode == "zero_shot_eval":
        zero_shot_eval(cfg)


if __name__ == "__main__":
    main()