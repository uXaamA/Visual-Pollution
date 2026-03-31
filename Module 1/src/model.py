"""
UrbanEye Module 1 — VP Detection Model
=======================================
Architecture:
  - CLIP ViT-L/14  → 768-dim frozen image embeddings
  - Classification head → 11-dim binary VP presence
  - Regression head     → 1-dim severity score [0,1]
  - LLaVA-1.6 / InternVL2 (QLoRA) → structured JSON output

Two modes:
  1. CLIP-Head mode:  fast, supervised training on Lahore labels
  2. VLM mode:        zero-shot or fine-tuned VLM inference for rich output
"""

import os
import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  CLIP Backbone (Frozen)
# ─────────────────────────────────────────────────────────────────────────────

class CLIPEmbedder(nn.Module):
    """
    Frozen CLIP ViT-L/14 image encoder.
    Outputs 768-dim embeddings per image.
    """

    def __init__(self, model_name: str = "openai/clip-vit-large-patch14", device: str = "cuda"):
        super().__init__()
        try:
            from transformers import CLIPVisionModel, CLIPImageProcessor
        except ImportError:
            raise ImportError("Run: pip install transformers")

        logger.info(f"Loading CLIP backbone: {model_name}")
        self.processor = CLIPImageProcessor.from_pretrained(model_name)
        self.model = CLIPVisionModel.from_pretrained(model_name)
        self.model.eval()

        # Freeze all CLIP parameters
        for param in self.model.parameters():
            param.requires_grad = False

        self.embed_dim = self.model.config.hidden_size   # 1024 for ViT-L
        self.proj_dim = 768  # project to 768 for downstream compatibility

        self.projection = nn.Linear(self.embed_dim, self.proj_dim, bias=False)

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pixel_values: [B, 3, H, W] normalized tensor
        Returns:
            embeddings: [B, 768]
        """
        outputs = self.model(pixel_values=pixel_values)
        # Use [CLS] token output
        cls_embed = outputs.last_hidden_state[:, 0, :]    # [B, 1024]
        projected = self.projection(cls_embed.float())    # [B, 768]
        return F.normalize(projected, dim=-1)

    def encode_pil(self, images: List[Image.Image]) -> torch.Tensor:
        """Encode PIL images directly using CLIP processor."""
        inputs = self.processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(next(self.parameters()).device)
        return self.forward(pixel_values)


# ─────────────────────────────────────────────────────────────────────────────
#  VP Detection Heads (Supervised Fine-tuning on Lahore)
# ─────────────────────────────────────────────────────────────────────────────

class VPDetectionHead(nn.Module):
    """
    Lightweight MLP heads on top of CLIP embeddings.
    - Multi-label classification (11 VP categories)
    - Severity regression (1 scalar)

    Used when fine-tuned on Lahore labeled data.
    Falls back to VLM for zero-shot inference.
    """

    def __init__(self, embed_dim: int = 768, num_categories: int = 11, dropout: float = 0.3):
        super().__init__()

        # Shared feature extractor
        self.shared = nn.Sequential(
            nn.Linear(embed_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Multi-label classification head (BCE loss)
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, num_categories),
        )

        # Severity regression head (MSE loss)
        self.severity_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),    # output in [0, 1]
        )

    def forward(self, embeddings: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            embeddings: [B, embed_dim]
        Returns:
            vp_logits:  [B, 11]  (raw logits for BCE)
            severity:   [B, 1]   (sigmoid output in [0,1])
        """
        features = self.shared(embeddings)
        vp_logits = self.classifier(features)
        severity = self.severity_head(features)
        return vp_logits, severity


class VPDetectionModel(nn.Module):
    """
    Full VP Detection model combining CLIP embedder + detection heads.
    Use this for supervised training on Lahore dataset.
    """

    def __init__(
        self,
        clip_model_name: str = "openai/clip-vit-large-patch14",
        num_categories: int = 11,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.clip = CLIPEmbedder(clip_model_name)
        self.heads = VPDetectionHead(
            embed_dim=768,
            num_categories=num_categories,
            dropout=dropout,
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            pixel_values: [B, 3, H, W]
        Returns:
            dict with keys: clip_embedding, vp_logits, severity
        """
        clip_emb = self.clip(pixel_values)           # [B, 768] — no_grad inside
        vp_logits, severity = self.heads(clip_emb)
        return {
            "clip_embedding": clip_emb,
            "vp_logits": vp_logits,
            "severity": severity.squeeze(-1),
        }

    def predict(
        self,
        pixel_values: torch.Tensor,
        threshold: float = 0.5,
    ) -> Dict[str, np.ndarray]:
        """Inference: returns numpy arrays."""
        self.eval()
        with torch.no_grad():
            out = self.forward(pixel_values)
        vp_probs = torch.sigmoid(out["vp_logits"]).cpu().numpy()
        vp_binary = (vp_probs >= threshold).astype(int)
        severity = out["severity"].cpu().numpy() * 9.0 + 1.0  # back to [1, 10]
        clip_emb = out["clip_embedding"].cpu().numpy()
        return {
            "vp_scores": vp_probs,
            "vp_presence": vp_binary,
            "severity_score": severity,
            "clip_embedding": clip_emb,
        }


# ─────────────────────────────────────────────────────────────────────────────
#  Multi-Task Loss
# ─────────────────────────────────────────────────────────────────────────────

class VPMultiTaskLoss(nn.Module):
    """
    Combined BCE (multi-label) + MSE (severity) loss.
    Optional class-weighted BCE for imbalanced categories.
    """

    def __init__(
        self,
        bce_weight: float = 1.0,
        mse_weight: float = 0.5,
        pos_weights: Optional[torch.Tensor] = None,   # [11] for class imbalance
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.mse_weight = mse_weight
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
        self.mse = nn.MSELoss()

    def forward(
        self,
        vp_logits: torch.Tensor,     # [B, 11]
        vp_labels: torch.Tensor,     # [B, 11] binary
        severity_pred: torch.Tensor, # [B]
        severity_true: torch.Tensor, # [B] in [0,1]
    ) -> Dict[str, torch.Tensor]:
        bce_loss = self.bce(vp_logits, vp_labels)
        mse_loss = self.mse(severity_pred, severity_true)
        total = self.bce_weight * bce_loss + self.mse_weight * mse_loss
        return {
            "total": total,
            "bce": bce_loss,
            "mse": mse_loss,
        }


# ─────────────────────────────────────────────────────────────────────────────
#  VLM Wrapper (LLaVA-1.6 with QLoRA)
# ─────────────────────────────────────────────────────────────────────────────

class VLMVPDetector:
    """
    LLaVA-1.6 (or InternVL2) wrapper for VP detection via structured prompting.

    Supports:
      - Zero-shot inference (no fine-tuning)
      - QLoRA fine-tuning on Lahore labels
      - Batch inference with JSON output parsing
    """

    def __init__(
        self,
        model_name: str = "llava-hf/llava-v1.6-mistral-7b-hf",
        use_4bit: bool = True,
        lora_cfg: Optional[Dict] = None,
        lora_checkpoint: Optional[str] = None,
        device: str = "cuda",
        cache_dir: str = ".cache/",
    ):
        self.model_name = model_name
        self.device = device
        self.lora_cfg = lora_cfg

        self._load_model(use_4bit, lora_checkpoint, cache_dir)

    def _load_model(self, use_4bit: bool, lora_ckpt: Optional[str], cache_dir: str):
        """Load VLM with optional 4-bit quantization and LoRA."""
        try:
            from transformers import (
                LlavaNextProcessor, LlavaNextForConditionalGeneration,
                BitsAndBytesConfig,
            )
        except ImportError:
            raise ImportError("Run: pip install transformers bitsandbytes")

        logger.info(f"Loading VLM: {self.model_name} (4bit={use_4bit})")

        bnb_config = None
        if use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )

        self.processor = LlavaNextProcessor.from_pretrained(
            self.model_name, cache_dir=cache_dir
        )
        self.model = LlavaNextForConditionalGeneration.from_pretrained(
            self.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.float16,
            cache_dir=cache_dir,
        )

        # Apply LoRA if checkpoint provided
        if lora_ckpt and Path(lora_ckpt).exists():
            self._load_lora(lora_ckpt)

        self.model.eval()
        logger.info("VLM loaded successfully")

    def _load_lora(self, checkpoint_path: str):
        """Load LoRA adapter weights."""
        try:
            from peft import PeftModel
        except ImportError:
            raise ImportError("Run: pip install peft")
        logger.info(f"Loading LoRA checkpoint: {checkpoint_path}")
        self.model = PeftModel.from_pretrained(self.model, checkpoint_path)

    def prepare_for_finetuning(self) -> "VLMVPDetector":
        """Apply QLoRA adapters for fine-tuning."""
        try:
            from peft import get_peft_model, LoraConfig, TaskType, prepare_model_for_kbit_training
        except ImportError:
            raise ImportError("Run: pip install peft")

        lora_cfg = self.lora_cfg or {}
        self.model = prepare_model_for_kbit_training(self.model)

        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_cfg.get("r", 16),
            lora_alpha=lora_cfg.get("lora_alpha", 32),
            lora_dropout=lora_cfg.get("lora_dropout", 0.05),
            bias=lora_cfg.get("bias", "none"),
            target_modules=lora_cfg.get(
                "target_modules", ["q_proj", "v_proj", "k_proj", "o_proj"]
            ),
        )
        self.model = get_peft_model(self.model, peft_config)
        self.model.print_trainable_parameters()
        self.model.train()
        return self

    def _build_prompt(self, system: str, user: str) -> str:
        """Build Mistral-style chat prompt for LLaVA-1.6."""
        return f"[INST] {system}\n\n{user} [/INST]"

    def infer_single(
        self,
        image: Image.Image,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 512,
    ) -> Dict[str, Any]:
        """Run inference on a single PIL image. Returns parsed dict."""
        prompt = self._build_prompt(system_prompt, user_prompt)
        inputs = self.processor(
            text=prompt, images=image, return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.1,
                do_sample=False,
                pad_token_id=self.processor.tokenizer.eos_token_id,
            )

        generated = output_ids[0][inputs["input_ids"].shape[-1]:]
        text = self.processor.decode(generated, skip_special_tokens=True)
        return self._parse_json_output(text)

    def infer_batch(
        self,
        images: List[Image.Image],
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 512,
    ) -> List[Dict[str, Any]]:
        """Run inference on a batch of images."""
        results = []
        for img in images:
            try:
                result = self.infer_single(img, system_prompt, user_prompt, max_new_tokens)
                results.append(result)
            except Exception as e:
                logger.warning(f"VLM inference failed for image: {e}")
                results.append(self._empty_result())
        return results

    @staticmethod
    def _parse_json_output(text: str) -> Dict[str, Any]:
        """Robustly extract JSON from VLM output."""
        # Try direct parse
        text = text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Try extracting JSON block
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass

        # Try markdown code block
        code_match = re.search(r'```(?:json)?\s*(.*?)\s*```', text, re.DOTALL)
        if code_match:
            try:
                return json.loads(code_match.group(1))
            except json.JSONDecodeError:
                pass

        logger.warning(f"Failed to parse VLM JSON output: {text[:200]}")
        return VLMVPDetector._empty_result()

    @staticmethod
    def _empty_result() -> Dict[str, Any]:
        from vp_categories import VP_CATEGORIES
        return {
            "vp_categories": {
                cat: {"present": False, "severity": 0.0, "description": "parse error"}
                for cat in VP_CATEGORIES
            },
            "overall_vp_score": 5,
            "reasoning": "parsing failed",
        }