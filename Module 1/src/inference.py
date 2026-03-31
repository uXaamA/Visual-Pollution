"""
UrbanEye Module 1 — Inference Pipeline
=======================================
Runs VP detection on a dataset of images and saves structured outputs.

Output schema per image:
{
  "image_id": str,
  "cluster_id": str,
  "vp_scores": [11-dim float],
  "vp_presence": [11-dim int],
  "vp_details": {category: {present, severity, description}},
  "severity_score": float (1-10),
  "overall_vp_score": int (1-10),
  "clip_embedding": [768-dim float],
  "reasoning": str,
  "source": "clip_head" | "vlm",
  "timestamp": str
}
"""

import os
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Union

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
import h5py

from model import VPDetectionModel, VLMVPDetector
from dataset import DHSImageDataset
from vp_categories import VP_CATEGORIES, VP_CATEGORY_IDX, format_user_prompt, SYSTEM_PROMPT

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  Output Schema Builder
# ─────────────────────────────────────────────────────────────────────────────

def build_image_output(
    image_id: str,
    cluster_id: str,
    vp_scores: np.ndarray,        # [11] floats in [0,1]
    vp_presence: np.ndarray,      # [11] binary ints
    clip_embedding: np.ndarray,   # [768]
    severity_score: float,        # [1, 10]
    vp_details: Optional[Dict] = None,
    overall_vp_score: Optional[int] = None,
    reasoning: str = "",
    source: str = "clip_head",
) -> Dict[str, Any]:
    """Build the canonical per-image output dict."""
    return {
        "image_id": image_id,
        "cluster_id": cluster_id,
        "vp_scores": vp_scores.tolist(),
        "vp_presence": vp_presence.tolist(),
        "vp_details": vp_details or {},
        "severity_score": float(severity_score),
        "overall_vp_score": overall_vp_score or int(round(severity_score)),
        "clip_embedding": clip_embedding.tolist(),
        "reasoning": reasoning,
        "source": source,
        "timestamp": datetime.utcnow().isoformat(),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  CLIP-Head Inference (Fast, supervised)
# ─────────────────────────────────────────────────────────────────────────────

class CLIPHeadInferencePipeline:
    """
    Fast inference using CLIP + fine-tuned MLP heads.
    Processes the full DHS dataset (~35K images) efficiently.
    """

    def __init__(
        self,
        model: VPDetectionModel,
        output_dir: str = "outputs/module1/",
        device: Optional[str] = None,
        threshold: float = 0.5,
        save_hdf5: bool = True,
    ):
        self.model = model
        self.threshold = threshold
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device).eval()
        self.save_hdf5 = save_hdf5

    def run(
        self,
        dataset: DHSImageDataset,
        batch_size: int = 32,
        num_workers: int = 4,
        save_json: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Run inference on entire dataset.
        Returns list of per-image output dicts.
        Saves to JSON + optional HDF5.
        """
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True,
        )

        all_outputs = []
        hdf5_path = self.output_dir / "clip_head_outputs.h5"

        logger.info(f"Running CLIP-head inference on {len(dataset)} images...")
        t0 = time.time()

        with torch.no_grad():
            for batch_idx, batch in enumerate(loader):
                pixel_values = batch["image_tensor"].to(self.device)

                with torch.cuda.amp.autocast():
                    preds = self.model.predict(pixel_values, threshold=self.threshold)

                B = pixel_values.shape[0]
                for i in range(B):
                    sev_score = float(preds["severity_score"][i])
                    out = build_image_output(
                        image_id=batch["image_id"][i],
                        cluster_id=batch["cluster_id"][i],
                        vp_scores=preds["vp_scores"][i],
                        vp_presence=preds["vp_presence"][i],
                        clip_embedding=preds["clip_embedding"][i],
                        severity_score=sev_score,
                        source="clip_head",
                    )
                    all_outputs.append(out)

                if (batch_idx + 1) % 50 == 0:
                    elapsed = time.time() - t0
                    n_done = (batch_idx + 1) * batch_size
                    logger.info(
                        f"  Processed {n_done}/{len(dataset)} images "
                        f"({elapsed:.1f}s, {n_done/elapsed:.1f} img/s)"
                    )

        logger.info(f"Inference complete: {len(all_outputs)} images in {time.time()-t0:.1f}s")

        if save_json:
            self._save_json(all_outputs)

        if self.save_hdf5:
            self._save_hdf5(all_outputs, hdf5_path)

        return all_outputs

    def _save_json(self, outputs: List[Dict]):
        path = self.output_dir / "vp_detections.json"
        # Save without clip embeddings to keep JSON small
        lite = [{k: v for k, v in o.items() if k != "clip_embedding"} for o in outputs]
        with open(path, "w") as f:
            json.dump(lite, f)
        logger.info(f"Saved JSON detections: {path}")

    def _save_hdf5(self, outputs: List[Dict], path: Path):
        """Save full outputs including embeddings in HDF5 format."""
        with h5py.File(path, "w") as f:
            n = len(outputs)
            f.create_dataset("vp_scores",     data=np.array([o["vp_scores"] for o in outputs], dtype=np.float32))
            f.create_dataset("vp_presence",   data=np.array([o["vp_presence"] for o in outputs], dtype=np.int8))
            f.create_dataset("clip_embedding",data=np.array([o["clip_embedding"] for o in outputs], dtype=np.float32))
            f.create_dataset("severity_score",data=np.array([o["severity_score"] for o in outputs], dtype=np.float32))

            dt = h5py.special_dtype(vlen=str)
            image_ids  = f.create_dataset("image_id",   shape=(n,), dtype=dt)
            cluster_ids = f.create_dataset("cluster_id", shape=(n,), dtype=dt)
            for i, o in enumerate(outputs):
                image_ids[i]   = o["image_id"]
                cluster_ids[i] = o["cluster_id"]

            f.attrs["vp_categories"] = VP_CATEGORIES
            f.attrs["n_images"] = n
            f.attrs["created"] = datetime.utcnow().isoformat()

        logger.info(f"Saved HDF5 outputs: {path} ({path.stat().st_size / 1e6:.1f} MB)")


# ─────────────────────────────────────────────────────────────────────────────
#  VLM Inference Pipeline (Rich, structured output)
# ─────────────────────────────────────────────────────────────────────────────

class VLMInferencePipeline:
    """
    Inference pipeline using VLM (LLaVA-1.6) for rich structured output.
    Slower than CLIP-head but provides per-category descriptions and reasoning.

    Recommended for:
      - Lahore qualitative validation
      - Zero-shot baseline evaluation
      - Pseudo-label generation
    """

    def __init__(
        self,
        vlm: VLMVPDetector,
        clip_model: VPDetectionModel,    # still needed for CLIP embeddings
        output_dir: str = "outputs/module1/",
        device: Optional[str] = None,
    ):
        self.vlm = vlm
        self.clip_model = clip_model
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.clip_model = self.clip_model.to(self.device).eval()

        self.user_prompt = format_user_prompt()

    def run_on_cluster(
        self,
        image_paths: List[str],
        cluster_id: str,
        save_intermediate: bool = True,
    ) -> List[Dict[str, Any]]:
        """Run VLM inference on all images of a single cluster."""
        outputs = []
        cluster_out_dir = self.output_dir / "clusters" / cluster_id
        cluster_out_dir.mkdir(parents=True, exist_ok=True)

        for img_path in image_paths:
            image_id = Path(img_path).stem

            # Check cache
            cache_path = cluster_out_dir / f"{image_id}.json"
            if cache_path.exists():
                with open(cache_path) as f:
                    outputs.append(json.load(f))
                continue

            # Load image
            try:
                img = Image.open(img_path).convert("RGB")
            except Exception as e:
                logger.warning(f"Cannot open image {img_path}: {e}")
                continue

            # Get CLIP embedding
            from torchvision import transforms
            transform = transforms.Compose([
                transforms.Resize((336, 336)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.48145466, 0.4578275, 0.40821073],
                    std=[0.26862954, 0.26130258, 0.27577711],
                ),
            ])
            pixel_values = transform(img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                clip_emb = self.clip_model.clip(pixel_values).cpu().numpy()[0]

            # VLM inference
            vlm_out = self.vlm.infer_single(img, SYSTEM_PROMPT, self.user_prompt)

            # Parse VLM output into standardized format
            out = self._parse_vlm_output(vlm_out, image_id, cluster_id, clip_emb)
            outputs.append(out)

            if save_intermediate:
                with open(cache_path, "w") as f:
                    safe = {k: v for k, v in out.items() if k != "clip_embedding"}
                    json.dump(safe, f, indent=2)

        return outputs

    @staticmethod
    def _parse_vlm_output(
        vlm_out: Dict[str, Any],
        image_id: str,
        cluster_id: str,
        clip_embedding: np.ndarray,
    ) -> Dict[str, Any]:
        """Convert VLM JSON output to canonical schema."""
        vp_details = vlm_out.get("vp_categories", {})

        vp_scores   = np.zeros(len(VP_CATEGORIES), dtype=np.float32)
        vp_presence = np.zeros(len(VP_CATEGORIES), dtype=np.int8)

        for cat in VP_CATEGORIES:
            idx = VP_CATEGORY_IDX[cat]
            cat_data = vp_details.get(cat, {})
            sev = float(cat_data.get("severity", 0.0))
            present = bool(cat_data.get("present", False))
            vp_scores[idx]   = sev
            vp_presence[idx] = int(present)

        overall_score = int(vlm_out.get("overall_vp_score", 5))
        reasoning = vlm_out.get("reasoning", "")

        # Derive severity_score from overall_vp_score
        severity_score = float(overall_score)

        return build_image_output(
            image_id=image_id,
            cluster_id=cluster_id,
            vp_scores=vp_scores,
            vp_presence=vp_presence,
            clip_embedding=clip_embedding,
            severity_score=severity_score,
            vp_details=vp_details,
            overall_vp_score=overall_score,
            reasoning=reasoning,
            source="vlm",
        )


# ─────────────────────────────────────────────────────────────────────────────
#  Cluster-Level Feature Aggregation
# ─────────────────────────────────────────────────────────────────────────────

def aggregate_cluster_features(
    image_outputs: List[Dict[str, Any]],
    cluster_id: str,
) -> Dict[str, Any]:
    """
    Aggregate per-image VP features to cluster level.
    Output used as input to Module 4 (AWI prediction).
    """
    if not image_outputs:
        return {}

    vp_scores    = np.array([o["vp_scores"] for o in image_outputs])      # [N, 11]
    vp_presence  = np.array([o["vp_presence"] for o in image_outputs])    # [N, 11]
    clip_embeds  = np.array([o["clip_embedding"] for o in image_outputs])  # [N, 768]
    severity     = np.array([o["severity_score"] for o in image_outputs])  # [N]

    return {
        "cluster_id": cluster_id,
        "n_images": len(image_outputs),
        # Per-category: mean score, prevalence, max
        "mean_vp_score":     vp_scores.mean(axis=0).tolist(),          # [11]
        "std_vp_score":      vp_scores.std(axis=0).tolist(),           # [11]
        "max_vp_score":      vp_scores.max(axis=0).tolist(),           # [11]
        "vp_prevalence":     vp_presence.mean(axis=0).tolist(),        # [11] fraction of images with each category
        # Severity
        "mean_severity":     float(severity.mean()),
        "max_severity":      float(severity.max()),
        "std_severity":      float(severity.std()),
        # CLIP embeddings
        "mean_clip_embedding": clip_embeds.mean(axis=0).tolist(),      # [768]
        # Overall VP intensity
        "overall_vp_density": float(vp_scores.mean()),
        "vp_categories": VP_CATEGORIES,
        "timestamp": datetime.utcnow().isoformat(),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Full Pipeline Runner
# ─────────────────────────────────────────────────────────────────────────────

class Module1Pipeline:
    """
    Orchestrates the full Module 1 inference pipeline:
    Images → CLIP embedding + VP detection → per-image JSON outputs + cluster features

    Usage:
        pipeline = Module1Pipeline(model, output_dir="outputs/module1/")
        pipeline.run_dataset(dhs_dataset, batch_size=32)
        pipeline.export_cluster_features("outputs/module1/cluster_features.json")
    """

    def __init__(
        self,
        model: VPDetectionModel,
        output_dir: str = "outputs/module1/",
        device: Optional[str] = None,
        vlm: Optional[VLMVPDetector] = None,   # optional for rich output
        use_vlm: bool = False,
    ):
        self.clip_pipeline = CLIPHeadInferencePipeline(
            model=model, output_dir=output_dir, device=device
        )
        self.vlm_pipeline = None
        if use_vlm and vlm is not None:
            self.vlm_pipeline = VLMInferencePipeline(
                vlm=vlm, clip_model=model, output_dir=output_dir, device=device
            )
        self.output_dir = Path(output_dir)
        self.all_outputs: List[Dict] = []
        self.cluster_features: Dict[str, Dict] = {}

    def run_dataset(
        self,
        dataset: DHSImageDataset,
        batch_size: int = 32,
        num_workers: int = 4,
    ):
        """Run full inference on DHS dataset."""
        self.all_outputs = self.clip_pipeline.run(
            dataset, batch_size=batch_size, num_workers=num_workers
        )
        self._compute_cluster_features()

    def _compute_cluster_features(self):
        """Group image outputs by cluster and aggregate."""
        cluster_groups: Dict[str, List] = {}
        for out in self.all_outputs:
            cid = out["cluster_id"]
            cluster_groups.setdefault(cid, []).append(out)

        for cluster_id, imgs in cluster_groups.items():
            self.cluster_features[cluster_id] = aggregate_cluster_features(imgs, cluster_id)

        logger.info(f"Computed features for {len(self.cluster_features)} clusters")

    def export_cluster_features(self, path: Optional[str] = None):
        """Save cluster-level features to JSON."""
        path = path or str(self.output_dir / "cluster_features.json")
        with open(path, "w") as f:
            json.dump(self.cluster_features, f, indent=2)
        logger.info(f"Cluster features saved: {path}")
        return path