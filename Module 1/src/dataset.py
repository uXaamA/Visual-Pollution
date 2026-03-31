"""
UrbanEye Module 1 — Dataset & Augmentation Pipeline
====================================================
Handles:
- Lahore labeled dataset (135 images, multi-label VP + severity)
- DHS unlabeled dataset (35K images, cluster-level AWI)
- Augmentation to ~1000 effective training samples
- Pseudo-label dataset wrapper for future self-training
"""

import os
import json
import random
import logging
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Any

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.transforms.functional as TF

from vp_categories import VP_CATEGORIES, VP_CATEGORY_IDX, NUM_VP_CATEGORIES

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  Augmentation Pipeline
# ─────────────────────────────────────────────────────────────────────────────

class VPAugmentation:
    """
    Augmentation pipeline designed for street-level VP detection.
    Preserves label semantics (no vertical flip — sky/ground must stay correct).
    """

    def __init__(self, cfg: dict, is_train: bool = True):
        self.is_train = is_train
        self.cfg = cfg

        self.base_transform = transforms.Compose([
            transforms.Resize((336, 336)),   # LLaVA-1.6 default input size
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],   # CLIP normalization
                std=[0.26862954, 0.26130258, 0.27577711],
            ),
        ])

        if is_train:
            self.aug_transform = transforms.Compose([
                transforms.RandomResizedCrop(
                    size=336,
                    scale=(1 - cfg.get("random_crop", 0.2), 1.0),
                    ratio=(0.85, 1.15),
                ),
                transforms.RandomHorizontalFlip(p=cfg.get("horizontal_flip_prob", 0.5)),
                transforms.RandomRotation(degrees=cfg.get("random_rotation_degrees", 15)),
                transforms.ColorJitter(
                    brightness=cfg.get("brightness_range", [0.7, 1.3]),
                    contrast=cfg.get("contrast_range", [0.7, 1.3]),
                    saturation=cfg.get("saturation_range", [0.7, 1.3]),
                    hue=cfg.get("hue_range", 0.1),
                ),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))],
                    p=cfg.get("gaussian_blur_prob", 0.3),
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.48145466, 0.4578275, 0.40821073],
                    std=[0.26862954, 0.26130258, 0.27577711],
                ),
            ])

    def __call__(self, img: Image.Image) -> torch.Tensor:
        if self.is_train:
            return self.aug_transform(img)
        return self.base_transform(img)

    def augment_pil(self, img: Image.Image) -> Image.Image:
        """Return augmented PIL image (for VLM inference, not tensor pipeline)."""
        cfg = self.cfg
        # Random crop
        w, h = img.size
        crop_ratio = random.uniform(1 - cfg.get("random_crop", 0.2), 1.0)
        new_w, new_h = int(w * crop_ratio), int(h * crop_ratio)
        left = random.randint(0, w - new_w)
        top = random.randint(0, h - new_h)
        img = img.crop((left, top, left + new_w, top + new_h))
        img = img.resize((336, 336), Image.LANCZOS)

        # Horizontal flip
        if random.random() < cfg.get("horizontal_flip_prob", 0.5):
            img = TF.hflip(img)

        # Color jitter (PIL-level)
        jitter = transforms.ColorJitter(
            brightness=cfg.get("brightness_range", [0.7, 1.3]),
            contrast=cfg.get("contrast_range", [0.7, 1.3]),
            saturation=cfg.get("saturation_range", [0.7, 1.3]),
            hue=cfg.get("hue_range", 0.1),
        )
        img = jitter(img)

        # Gaussian blur
        if random.random() < cfg.get("gaussian_blur_prob", 0.3):
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 2.0)))

        return img


# ─────────────────────────────────────────────────────────────────────────────
#  Lahore Labeled Dataset (Fine-tuning)
# ─────────────────────────────────────────────────────────────────────────────

class LahoreVPDataset(Dataset):
    """
    Labeled dataset from Lahore field collection.
    ~135 images with multi-label VP categories + severity scores.

    Expected CSV columns:
        image_path, garbage, litter, broken_road, dirty_road, sewage,
        construction, broken_infra, wires, weeds, banners, graffiti,
        severity_score, cluster_id (optional)
    """

    def __init__(
        self,
        annotations_csv: str,
        image_root: str,
        augmentation_cfg: dict,
        is_train: bool = True,
        augment_multiplier: int = 8,     # repeat each sample N times with augmentation
        split: str = "train",            # "train" | "val" | "test"
        val_ratio: float = 0.15,
        test_ratio: float = 0.10,
        seed: int = 42,
    ):
        super().__init__()
        self.image_root = Path(image_root)
        self.is_train = is_train
        self.augment_multiplier = augment_multiplier if is_train else 1
        self.augmenter = VPAugmentation(augmentation_cfg, is_train=is_train)

        # Load annotations
        df = pd.read_csv(annotations_csv)
        df = self._validate_and_clean(df)

        # Cluster-level split to prevent leakage
        df = self._cluster_split(df, split, val_ratio, test_ratio, seed)
        self.annotations = df.reset_index(drop=True)

        logger.info(
            f"LahoreVPDataset [{split}]: {len(self.annotations)} base images, "
            f"{len(self.annotations) * self.augment_multiplier} effective samples"
        )

    def _validate_and_clean(self, df: pd.DataFrame) -> pd.DataFrame:
        required_cols = ["image_path"] + VP_CATEGORIES + ["severity_score"]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Annotation CSV missing columns: {missing}")

        # Clamp severity to [1, 10]
        df["severity_score"] = df["severity_score"].clip(1, 10)

        # Binary presence columns (handle floats 0/1 or True/False)
        for cat in VP_CATEGORIES:
            df[cat] = df[cat].astype(float).round().astype(int).clip(0, 1)

        # Drop rows with missing images (warn)
        valid_mask = df["image_path"].apply(
            lambda p: (self.image_root / p).exists()
        )
        if not valid_mask.all():
            missing_n = (~valid_mask).sum()
            logger.warning(f"Skipping {missing_n} rows with missing image files")
        return df[valid_mask].copy()

    def _cluster_split(
        self, df: pd.DataFrame, split: str,
        val_ratio: float, test_ratio: float, seed: int
    ) -> pd.DataFrame:
        """Split at cluster level to prevent train/val leakage."""
        rng = np.random.RandomState(seed)

        if "cluster_id" in df.columns:
            clusters = df["cluster_id"].unique()
            rng.shuffle(clusters)
        else:
            # Treat each image as its own cluster (worst case)
            logger.warning("No cluster_id column; splitting by image index")
            df = df.copy()
            df["cluster_id"] = np.arange(len(df))
            clusters = df["cluster_id"].unique()
            rng.shuffle(clusters)

        n = len(clusters)
        n_test = max(1, int(n * test_ratio))
        n_val = max(1, int(n * val_ratio))
        n_train = n - n_test - n_val

        test_clusters  = set(clusters[:n_test])
        val_clusters   = set(clusters[n_test:n_test + n_val])
        train_clusters = set(clusters[n_test + n_val:])

        split_map = {"train": train_clusters, "val": val_clusters, "test": test_clusters}
        chosen = split_map[split]
        return df[df["cluster_id"].isin(chosen)].copy()

    def __len__(self) -> int:
        return len(self.annotations) * self.augment_multiplier

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        base_idx = idx % len(self.annotations)
        row = self.annotations.iloc[base_idx]

        # Load image
        img_path = self.image_root / row["image_path"]
        img = Image.open(img_path).convert("RGB")

        # Augment (PIL level for VLM) + Tensor transform
        if self.is_train and idx >= len(self.annotations):
            img_pil = self.augmenter.augment_pil(img)
        else:
            img_pil = img.resize((336, 336), Image.LANCZOS)

        img_tensor = self.augmenter(img_pil if self.is_train else img)

        # Labels
        vp_labels = torch.tensor(
            [float(row[cat]) for cat in VP_CATEGORIES], dtype=torch.float32
        )
        severity = torch.tensor(
            (row["severity_score"] - 1.0) / 9.0,   # normalize to [0, 1]
            dtype=torch.float32
        )

        return {
            "image_tensor": img_tensor,
            "image_pil": img_pil,         # kept for VLM forward pass
            "vp_labels": vp_labels,        # [11] binary
            "severity": severity,           # scalar [0, 1]
            "image_id": str(row["image_path"]),
            "cluster_id": str(row.get("cluster_id", "")),
        }


# ─────────────────────────────────────────────────────────────────────────────
#  DHS Unlabeled Dataset (Inference / Pseudo-labeling)
# ─────────────────────────────────────────────────────────────────────────────

class DHSImageDataset(Dataset):
    """
    Large-scale unlabeled dataset (~35K images) from DHS survey clusters.
    Used for:
      1. CLIP embedding extraction
      2. VLM inference (VP detection)
      3. Pseudo-label generation for self-training

    Folder structure:
        data_root/
          BD/Barisal/BD-2017-7Z-00000065/<images>
          IA/Delhi/IA-2015-7-00250004/<images>
          PK/Lahore/PK-2017-7-00000148/<images>
          ...
    """

    def __init__(
        self,
        data_root: str,
        dhs_metadata_csv: Optional[str] = None,    # cluster_id → AWI mapping
        image_extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".JPG"),
        transform: Optional[transforms.Compose] = None,
        max_images_per_cluster: Optional[int] = None,
        countries: Optional[List[str]] = None,      # filter by country codes
    ):
        self.data_root = Path(data_root)
        self.transform = transform or transforms.Compose([
            transforms.Resize((336, 336)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711],
            ),
        ])

        # Load AWI metadata if provided
        self.awi_map: Dict[str, float] = {}
        if dhs_metadata_csv and Path(dhs_metadata_csv).exists():
            meta = pd.read_csv(dhs_metadata_csv)
            if "cluster_id" in meta.columns and "asset_index" in meta.columns:
                self.awi_map = dict(zip(meta["cluster_id"], meta["asset_index"]))

        # Discover all images
        self.samples = self._discover_images(
            image_extensions, max_images_per_cluster, countries
        )
        logger.info(f"DHSImageDataset: {len(self.samples)} images discovered")

    def _discover_images(
        self,
        extensions: Tuple[str, ...],
        max_per_cluster: Optional[int],
        countries: Optional[List[str]],
    ) -> List[Dict[str, Any]]:
        samples = []
        country_dirs = sorted(self.data_root.iterdir())

        for country_dir in country_dirs:
            if not country_dir.is_dir():
                continue
            country_code = country_dir.name
            if countries and country_code not in countries:
                continue

            for city_dir in sorted(country_dir.iterdir()):
                if not city_dir.is_dir():
                    continue

                for cluster_dir in sorted(city_dir.iterdir()):
                    if not cluster_dir.is_dir():
                        continue
                    cluster_id = cluster_dir.name

                    images = [
                        p for p in sorted(cluster_dir.iterdir())
                        if p.suffix in extensions
                    ]

                    if max_per_cluster:
                        images = images[:max_per_cluster]

                    awi = self.awi_map.get(cluster_id, None)

                    for img_path in images:
                        samples.append({
                            "image_path": str(img_path),
                            "image_id": img_path.stem,
                            "cluster_id": cluster_id,
                            "city": city_dir.name,
                            "country": country_code,
                            "awi": awi,
                        })
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        img = Image.open(sample["image_path"]).convert("RGB")
        img_tensor = self.transform(img)

        return {
            "image_tensor": img_tensor,
            "image_id": sample["image_id"],
            "cluster_id": sample["cluster_id"],
            "city": sample["city"],
            "country": sample["country"],
            "awi": sample["awi"] if sample["awi"] is not None else float("nan"),
            "image_path": sample["image_path"],
        }

    def get_cluster_image_paths(self, cluster_id: str) -> List[str]:
        return [s["image_path"] for s in self.samples if s["cluster_id"] == cluster_id]

    def unique_clusters(self) -> List[str]:
        return sorted(set(s["cluster_id"] for s in self.samples))


# ─────────────────────────────────────────────────────────────────────────────
#  Pseudo-Label Dataset (Self-Training)
# ─────────────────────────────────────────────────────────────────────────────

class PseudoLabelDataset(Dataset):
    """
    Combines labeled Lahore data with high-confidence pseudo-labeled DHS images.
    Used in self-training loop after initial fine-tuning.
    """

    def __init__(
        self,
        labeled_dataset: LahoreVPDataset,
        pseudo_label_json: str,              # path to saved inference outputs
        confidence_threshold: float = 0.85, # min confidence to include pseudo-labels
        pseudo_weight: float = 0.5,         # relative sampling weight vs. labeled data
    ):
        self.labeled = labeled_dataset
        self.pseudo_weight = pseudo_weight

        self.pseudo_samples = []
        if Path(pseudo_label_json).exists():
            with open(pseudo_label_json) as f:
                all_pseudo = json.load(f)

            for item in all_pseudo:
                conf = item.get("confidence", 0.0)
                if conf >= confidence_threshold:
                    self.pseudo_samples.append(item)

        logger.info(
            f"PseudoLabelDataset: {len(self.labeled)} labeled + "
            f"{len(self.pseudo_samples)} pseudo-labeled samples"
        )

    def __len__(self) -> int:
        return len(self.labeled) + len(self.pseudo_samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if idx < len(self.labeled):
            return self.labeled[idx]

        ps = self.pseudo_samples[idx - len(self.labeled)]
        img = Image.open(ps["image_path"]).convert("RGB")
        img = img.resize((336, 336), Image.LANCZOS)

        augmenter = self.labeled.augmenter
        img_tensor = augmenter(img)

        vp_labels = torch.tensor(ps["vp_presence"], dtype=torch.float32)
        severity = torch.tensor(
            (ps["severity_score"] - 1.0) / 9.0, dtype=torch.float32
        )

        return {
            "image_tensor": img_tensor,
            "image_pil": img,
            "vp_labels": vp_labels,
            "severity": severity,
            "image_id": ps["image_id"],
            "cluster_id": ps.get("cluster_id", ""),
            "is_pseudo": True,
        }


# ─────────────────────────────────────────────────────────────────────────────
#  Collate Function
# ─────────────────────────────────────────────────────────────────────────────

def vp_collate_fn(batch: List[Dict]) -> Dict[str, Any]:
    """Custom collate that handles PIL images alongside tensors."""
    return {
        "image_tensor": torch.stack([b["image_tensor"] for b in batch]),
        "image_pil":    [b["image_pil"] for b in batch],
        "vp_labels":    torch.stack([b["vp_labels"] for b in batch]),
        "severity":     torch.stack([b["severity"] for b in batch]),
        "image_id":     [b["image_id"] for b in batch],
        "cluster_id":   [b["cluster_id"] for b in batch],
    }


def build_dataloaders(
    labeled_cfg: dict,
    augmentation_cfg: dict,
    batch_size: int = 4,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build train/val/test DataLoaders from Lahore dataset."""

    train_ds = LahoreVPDataset(**labeled_cfg, augmentation_cfg=augmentation_cfg, split="train")
    val_ds   = LahoreVPDataset(**labeled_cfg, augmentation_cfg=augmentation_cfg, split="val",  is_train=False, augment_multiplier=1)
    test_ds  = LahoreVPDataset(**labeled_cfg, augmentation_cfg=augmentation_cfg, split="test", is_train=False, augment_multiplier=1)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, collate_fn=vp_collate_fn, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=vp_collate_fn, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=vp_collate_fn, pin_memory=True,
    )
    return train_loader, val_loader, test_loader