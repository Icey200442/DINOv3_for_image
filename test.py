"""
DINOv3 Tampering Detection — Inference / Test Script
======================================================
Load a trained checkpoint and run inference.

Usage:
    # JSON file (with ground truth — prints metrics)
    python test.py --checkpoint ./checkpoints/best.pt --json ./data/test.json

    # Single image
    python test.py --checkpoint ./checkpoints/best.pt --image ./test.jpg

    # Entire folder
    python test.py --checkpoint ./checkpoints/best.pt --folder ./test_images/

    # Interactive mode (type image paths one by one)
    python test.py --checkpoint ./checkpoints/best.pt --interactive

JSON format (same as training):
    [{"path": "/path/to/img.jpg", "label": 0}, ...]
    label 0 = authentic, label 1 = tampered
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# re-use the model definitions from train.py
from train import (
    BinaryClassificationHead,
    TrainingConfig,
    build_model,
    extract_cls_token,
    make_transforms,
)

logging.basicConfig(
    stream=sys.stdout,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def load_checkpoint(
    checkpoint_path: str, device: torch.device, model_name: str
) -> tuple[nn.Module, nn.Module, dict]:
    """Load a saved checkpoint and return (backbone, head, metadata)."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Rebuild model from the stored config (or fall back to default)
    saved_cfg: Optional[TrainingConfig] = ckpt.get("config")

    if saved_cfg is not None:
        cfg = saved_cfg
    else:
        cfg = TrainingConfig(model_name=model_name)

    backbone, head = build_model(cfg)
    backbone.load_state_dict(ckpt["lora_state_dict"], strict=True)
    head.load_state_dict(ckpt["head_state_dict"], strict=True)

    backbone.to(device)
    head.to(device)
    backbone.eval()
    head.eval()

    meta = {
        "epoch": ckpt.get("epoch", "?"),
        "val_metric": ckpt.get("metric", "?"),
    }
    logger.info("Loaded checkpoint epoch=%s  val_metric=%s", meta["epoch"], meta["val_metric"])
    return backbone, head, meta


@torch.no_grad()
def predict_single(
    backbone: nn.Module,
    head: nn.Module,
    image_path: str,
    transform,
    device: torch.device,
) -> dict:
    """Run inference on one image. Returns probability & prediction."""
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    feats = extract_cls_token(backbone, tensor)
    logit = head(feats).squeeze(-1)
    prob = torch.sigmoid(logit).item()

    return {
        "path": image_path,
        "prob_tampered": prob,
        "prob_authentic": 1.0 - prob,
        "prediction": "TAMPERED" if prob > 0.5 else "AUTHENTIC",
        "confidence": prob if prob > 0.5 else 1.0 - prob,
    }


@torch.no_grad()
def predict_folder(
    backbone: nn.Module,
    head: nn.Module,
    folder_path: str,
    transform,
    device: torch.device,
    extensions: tuple = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"),
) -> list[dict]:
    """Run inference on all images in a folder."""
    folder = Path(folder_path)
    image_paths = sorted(
        p for p in folder.rglob("*") if p.suffix.lower() in extensions
    )
    if not image_paths:
        logger.warning("No images found in %s", folder_path)
        return []

    results = []
    for path in tqdm(image_paths, desc="Inference"):
        result = predict_single(backbone, head, str(path), transform, device)
        results.append(result)

    # summary
    tampered_count = sum(1 for r in results if r["prediction"] == "TAMPERED")
    authentic_count = len(results) - tampered_count
    logger.info(
        "Folder summary: %d images → %d tampered, %d authentic",
        len(results), tampered_count, authentic_count,
    )
    return results


@torch.no_grad()
def predict_json(
    backbone: nn.Module,
    head: nn.Module,
    json_path: str,
    transform,
    device: torch.device,
    output_csv: str | None = None,
) -> list[dict]:
    """
    Run inference on all images listed in a JSON file.
    Computes metrics against ground truth labels.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    logger.info("JSON file: %s  (%d samples)", json_path, len(samples))

    results = []
    all_labels = []
    all_preds = []
    correct = 0

    for item in tqdm(samples, desc="Inference"):
        path = item["path"]
        gt_label = int(item["label"])

        try:
            img = Image.open(path).convert("RGB")
        except (FileNotFoundError, OSError) as e:
            logger.warning("Skipping %s: %s", path, e)
            continue

        tensor = transform(img).unsqueeze(0).to(device)
        feats = extract_cls_token(backbone, tensor)
        logit = head(feats).squeeze(-1)
        prob = torch.sigmoid(logit).item()
        pred = 1 if prob > 0.5 else 0

        all_labels.append(gt_label)
        all_preds.append(pred)
        if pred == gt_label:
            correct += 1

        results.append({
            "path": path,
            "label": gt_label,
            "prediction": pred,
            "prob_tampered": round(prob, 4),
            "correct": pred == gt_label,
        })

    # ---- metrics ----
    n = len(all_labels)
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)

    try:
        auc = roc_auc_score(all_labels, all_preds)
    except ValueError:
        auc = 0.0

    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1] if cm.shape == (2, 2) else (0, 0, 0, 0)

    logger.info("=" * 60)
    logger.info("  JSON Test Results  (%d images)", n)
    logger.info("=" * 60)
    logger.info("  Accuracy:   %.4f", acc)
    logger.info("  Precision:  %.4f", prec)
    logger.info("  Recall:     %.4f", rec)
    logger.info("  F1-score:   %.4f", f1)
    logger.info("  AUC:        %.4f", auc)
    logger.info("  ─────────────────────────")
    logger.info("  TN=%d   FP=%d", tn, fp)
    logger.info("  FN=%d   TP=%d", fn, tp)
    logger.info("=" * 60)

    if output_csv:
        import csv
        with open(output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        logger.info("Results saved to %s", output_csv)

    return results


def main():
    parser = argparse.ArgumentParser(
        description="DINOv3 tampering detection inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to a saved .pt checkpoint (e.g., checkpoints/best.pt)")
    parser.add_argument("--json", type=str, default=None,
                        help="JSON file with images & ground truth labels")
    parser.add_argument("--image", type=str, default=None,
                        help="Path to a single image")
    parser.add_argument("--folder", type=str, default=None,
                        help="Path to a folder of images")
    parser.add_argument("--interactive", action="store_true",
                        help="Interactive mode — type paths one by one")
    parser.add_argument("--model_name", type=str, default="facebook/dinov3-vitb-p16",
                        help="Backbone model id (used when no config is stored in the checkpoint)")
    parser.add_argument("--image_size", type=int, default=224,
                        help="Input resolution")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device: 'cuda' or 'cpu'")
    parser.add_argument("--output_csv", type=str, default=None,
                        help="Save results to CSV")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # ---- load ----
    backbone, head, meta = load_checkpoint(args.checkpoint, device, args.model_name)
    transform = make_transforms(args.image_size, is_train=False)

    # ---- inference ----
    if args.json:
        predict_json(backbone, head, args.json, transform, device, output_csv=args.output_csv)

    elif args.image:
        result = predict_single(backbone, head, args.image, transform, device)
        print("\n" + "=" * 60)
        print(f"  Image:        {result['path']}")
        print(f"  Prediction:   {result['prediction']}")
        print(f"  P(tampered):  {result['prob_tampered']:.4f}")
        print(f"  P(authentic): {result['prob_authentic']:.4f}")
        print(f"  Confidence:   {result['confidence']:.4f}")
        print("=" * 60)

    elif args.folder:
        results = predict_folder(backbone, head, args.folder, transform, device)

        # print table
        print(f"\n{'Path':<60} {'Prediction':>12} {'P(tampered)':>12}")
        print("-" * 86)
        for r in results:
            name = r["path"] if len(r["path"]) <= 58 else "..." + r["path"][-55:]
            print(f"{name:<60} {r['prediction']:>12} {r['prob_tampered']:>12.4f}")

        if args.output_csv:
            import csv
            with open(args.output_csv, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=results[0].keys())
                writer.writeheader()
                writer.writerows(results)
            logger.info("Results saved to %s", args.output_csv)

    elif args.interactive:
        print("\nInteractive mode — enter image paths (or 'quit' to exit):\n")
        while True:
            path = input("Image path > ").strip()
            if path.lower() in ("quit", "exit", "q"):
                break
            if not path:
                continue
            try:
                result = predict_single(backbone, head, path, transform, device)
                print(f"  → {result['prediction']}  "
                      f"(tampered={result['prob_tampered']:.4f}, "
                      f"authentic={result['prob_authentic']:.4f})")
            except FileNotFoundError:
                print(f"  × File not found: {path}")
            except Exception as e:
                print(f"  × Error: {e}")

    else:
        print("Specify --image, --folder, or --interactive.  Use -h for help.")


if __name__ == "__main__":
    main()
