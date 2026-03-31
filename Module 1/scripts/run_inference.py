"""
UrbanEye Module 1 — Inference Runner
======================================
Runs full VP detection pipeline on DHS dataset.

Usage:
    # Run CLIP-head inference on full dataset
    python run_inference.py --data_root /path/to/dataset --checkpoint checkpoints/module1/best_model.pt

    # Run VLM zero-shot on a single cluster
    python run_inference.py --mode vlm --cluster PK-2017-7-00000148 --data_root /path/to/dataset

    # Batch VLM inference on all PK clusters
    python run_inference.py --mode vlm --country PK --data_root /path/to/dataset
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from model import VPDetectionModel, VLMVPDetector
from dataset import DHSImageDataset
from inference import CLIPHeadInferencePipeline, VLMInferencePipeline, Module1Pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--data_root", required=True, help="Path to dataset root")
    parser.add_argument("--checkpoint", default=None, help="CLIP-head checkpoint path")
    parser.add_argument("--mode", choices=["clip_head", "vlm"], default="clip_head")
    parser.add_argument("--country", nargs="+", default=None, help="Filter by country codes")
    parser.add_argument("--cluster", default=None, help="Single cluster ID for VLM mode")
    parser.add_argument("--output_dir", default="outputs/module1/")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load CLIP-head model
    model = VPDetectionModel(
        clip_model_name=cfg["model"]["clip_backbone"],
        num_categories=len(cfg["vp_categories"]),
    )

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.heads.load_state_dict(ckpt["model_heads_state_dict"])
        model.clip.projection.load_state_dict(ckpt["clip_projection_state_dict"])
        logger.info(f"Loaded checkpoint: {args.checkpoint}")

    if args.mode == "clip_head":
        # Fast batch inference on full dataset
        dataset = DHSImageDataset(
            data_root=args.data_root,
            dhs_metadata_csv=cfg["paths"]["dhs_metadata"],
            countries=args.country,
        )

        pipeline = Module1Pipeline(
            model=model,
            output_dir=args.output_dir,
            device=device,
        )
        pipeline.run_dataset(dataset, batch_size=args.batch_size, num_workers=args.num_workers)
        pipeline.export_cluster_features()

    elif args.mode == "vlm":
        vlm = VLMVPDetector(
            model_name=cfg["model"]["vlm_backbone"],
            use_4bit=cfg["model"]["use_4bit_quantization"],
            lora_checkpoint=args.checkpoint,
            device=device,
            cache_dir=cfg["paths"]["cache_dir"],
        )

        vlm_pipeline = VLMInferencePipeline(
            vlm=vlm,
            clip_model=model,
            output_dir=args.output_dir,
            device=device,
        )

        # Get image paths for the specified cluster
        dataset = DHSImageDataset(data_root=args.data_root, countries=args.country)

        if args.cluster:
            image_paths = dataset.get_cluster_image_paths(args.cluster)
            logger.info(f"Running VLM on cluster {args.cluster}: {len(image_paths)} images")
            outputs = vlm_pipeline.run_on_cluster(image_paths, args.cluster)
            logger.info(f"Completed: {len(outputs)} images processed")
        else:
            clusters = dataset.unique_clusters()
            logger.info(f"Running VLM on {len(clusters)} clusters")
            for cluster_id in clusters:
                image_paths = dataset.get_cluster_image_paths(cluster_id)
                vlm_pipeline.run_on_cluster(image_paths, cluster_id)
                logger.info(f"  ✓ {cluster_id} ({len(image_paths)} images)")


if __name__ == "__main__":
    main()