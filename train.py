"""
DINOv3-based Image Tampering Detection — Binary Classification
================================================================
- Backbone: DINOv3ViT, completely frozen
- LoRA: applied to attention q_proj / v_proj for parameter-efficient adaptation
- Head: newly added binary classification MLP, fully trainable

Usage (JSON format — recommended):
    python train.py --train_json /path/to/train.json        \\
                    --val_json /path/to/test.json           \\
                    --epochs 30 --batch_size 32 --lr 1e-3   \\
                    --output_dir ./checkpoints

Usage (ImageFolder format):
    python train.py --train_dir ./data/train --val_dir ./data/val  \\
                    --epochs 30 --batch_size 32 --lr 1e-3          \\
                    --output_dir ./checkpoints

JSON format:
    [{"path": "/path/to/image.jpg", "label": 0}, ...]
    label 0 = authentic, label 1 = tampered

ImageFolder layout:
    train/
      authentic/   ← label 0
      tampered/    ← label 1
"""

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder

from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    stream=sys.stdout,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# ===========================================================================
# Configuration
# ===========================================================================
@dataclass
class TrainingConfig:
    # ---- data ----
    train_json: str = ""                      # path to train JSON file
    val_json: str = ""                        # path to val JSON file
    train_dir: str = ""                       # ImageFolder root for training
    val_dir: str = ""                         # ImageFolder root for validation
    image_size: int = 224                     # input resolution (DINOv3-B uses 224)
    num_workers: int = 4
    val_split: float = 0.1                    # validation split ratio (only when val_json is empty)

    # ---- model ----
    model_name: str = "facebook/dinov3-vit7b16-pretrain-lvd1689m"   # HF model id or local path
    num_classes: int = 2                      # binary classification
    dropout: float = 0.3                      # dropout in classification head

    # ---- LoRA ----
    lora_r: int = 8                           # LoRA rank
    lora_alpha: int = 16                      # LoRA scaling factor
    lora_dropout: float = 0.1                 # LoRA dropout
    lora_target_modules: tuple = ("q_proj", "v_proj")  # modules to attach LoRA

    # ---- training ----
    epochs: int = 30
    batch_size: int = 32
    lr: float = 1e-3                          # learning rate for head + LoRA
    weight_decay: float = 1e-4
    warmup_ratio: float = 0.05
    label_smoothing: float = 0.0
    grad_clip_norm: float = 1.0
    pos_weight: float = 1.0                   # BCE pos_weight (>1 to upweight tampered class)

    # ---- scheduler ----
    lr_scheduler: str = "cosine"              # "cosine" | "step" | "none"

    # ---- output ----
    output_dir: str = "./checkpoints"
    save_best_only: bool = True
    early_stop_patience: int = 10

    # ---- misc ----
    seed: int = 42
    fp16: bool = True                         # mixed-precision (CUDA only)
    log_interval: int = 20                    # steps between logging
    val_interval: int = 1                     # epochs between validation


# ===========================================================================
# Dataset helpers
# ===========================================================================
def make_transforms(image_size: int, is_train: bool) -> transforms.Compose:
    """
    Build transforms for arbitrary-sized inputs.

    DINOv3 uses RoPE → naturally supports any resolution.
    We resize the shorter side to image_size (keeping aspect ratio),
    then pad to a square for batch collation (no information loss from cropping).

    image_size: target size for the shorter edge (e.g., 224, 448, 518)
    """
    if is_train:
        return transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])


class JSONDataset(Dataset):
    """
    Dataset that reads image paths and labels from a JSON file.

    Expected JSON format:
        [{"path": "/absolute/path/to/img.jpg", "label": 0}, ...]

    label 0 = authentic (negative), label 1 = tampered (positive).

    Images are resized so the *shorter side* = target_size, preserving aspect ratio.
    Batch collation pads to the largest H/W within each batch.
    """

    def __init__(self, json_path: str, transform=None, target_size: int = 224,
                 check_paths: bool = True):
        self.transform = transform
        self.target_size = target_size

        with open(json_path, "r", encoding="utf-8") as f:
            samples = json.load(f)

        self.samples: list[dict] = samples
        self._check_and_warn(check_paths)

        labels = [s["label"] for s in self.samples]
        n_0 = labels.count(0)
        n_1 = labels.count(1)
        logger.info("JSON dataset loaded: %s", json_path)
        logger.info("  Total: %d  |  label=0 (authentic): %d  |  label=1 (tampered): %d",
                    len(labels), n_0, n_1)
        logger.info("  Target shorter side: %d px (aspect ratio preserved)", target_size)

    def _check_and_warn(self, check: bool):
        if not check:
            return
        missing = 0
        for s in self.samples[:20]:          # spot-check first 20
            if not os.path.isfile(s["path"]):
                missing += 1
        if missing > 0:
            logger.warning("  %d / 20 spot-checked images are missing — verify your paths!", missing)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        item = self.samples[idx]
        path = item["path"]
        label = item["label"]

        # Handle missing images gracefully
        try:
            img = Image.open(path).convert("RGB")
        except (FileNotFoundError, OSError) as e:
            logger.warning("Missing/corrupt image: %s → skipping (error: %s)", path, e)
            fallback_idx = (idx + 1) % len(self)
            return self.__getitem__(fallback_idx)

        # Resize: shorter side → target_size, preserve aspect ratio
        w, h = img.size
        if h < w:
            new_h = self.target_size
            new_w = int(w * self.target_size / h)
        else:
            new_w = self.target_size
            new_h = int(h * self.target_size / w)
        img = img.resize((new_w, new_h), Image.BILINEAR)

        if self.transform:
            img = self.transform(img)

        return img, torch.tensor(label, dtype=torch.float32)


def collate_variable_sizes(batch: list) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Collate images of different sizes by padding to the max H/W within the batch.

    Returns (images, labels) where images is [B, 3, maxH, maxW] padded with 0.
    DINOv3 handles padding naturally (zero pixels contribute zero features
    after patch embedding).
    """
    images, labels = zip(*batch)
    labels = torch.stack(labels)

    # Find max dimensions
    max_h = max(img.shape[1] for img in images)
    max_w = max(img.shape[2] for img in images)

    # Pad each image (pad order: left, top, right, bottom ... for last 2 dims)
    padded = []
    for img in images:
        _, h, w = img.shape
        pad_h = max_h - h
        pad_w = max_w - w
        img = F.pad(img, [0, pad_w, 0, pad_h], value=0.0)       # only pad right & bottom
        padded.append(img)

    return torch.stack(padded), labels


def build_dataloaders(cfg: TrainingConfig) -> tuple[DataLoader, DataLoader]:
    """Build train/val dataloaders from JSON files or ImageFolder directories."""

    train_transform = make_transforms(cfg.image_size, is_train=True)
    val_transform   = make_transforms(cfg.image_size, is_train=False)

    # --- JSON mode (priority) ---
    if cfg.train_json:
        full_train_ds = JSONDataset(cfg.train_json, transform=train_transform,
                                    target_size=cfg.image_size)

        if cfg.val_json:
            # separate val json provided
            train_ds = full_train_ds
            val_ds   = JSONDataset(cfg.val_json, transform=val_transform,
                                   target_size=cfg.image_size)
        else:
            # split a portion from training json
            total = len(full_train_ds)
            val_size = max(1, int(total * cfg.val_split))
            train_size = total - val_size
            indices = torch.randperm(total, generator=torch.Generator().manual_seed(cfg.seed))
            train_ds = torch.utils.data.Subset(full_train_ds, indices[:train_size].tolist())
            val_ds   = torch.utils.data.Subset(full_train_ds, indices[train_size:].tolist())
            logger.info("Split from train JSON: %d train / %d val (split=%.0f%%)",
                        train_size, val_size, 100 * cfg.val_split)

        use_collate = collate_variable_sizes

    # --- ImageFolder mode (fallback) ---
    elif cfg.train_dir:
        train_ds = ImageFolder(cfg.train_dir, transform=train_transform)
        val_ds   = ImageFolder(cfg.val_dir,   transform=val_transform)
        use_collate = None
        logger.info("Train classes: %s → %s", train_ds.classes, train_ds.class_to_idx)

    else:
        raise ValueError("Either --train_json or --train_dir must be provided.")

    logger.info("Train samples: %d  |  Val samples: %d", len(train_ds), len(val_ds))

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=True, drop_last=True,
        collate_fn=use_collate,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size * 2, shuffle=False,
        num_workers=max(1, cfg.num_workers // 2), pin_memory=True,
        collate_fn=use_collate,
    )
    return train_loader, val_loader


# ===========================================================================
# Model Builder
# ===========================================================================
class BinaryClassificationHead(nn.Module):
    """MLP head that sits on top of the frozen backbone's [CLS] token."""

    def __init__(self, in_features: int, hidden_dim: int = 512, dropout: float = 0.3):
        super().__init__()
        self.norm = nn.LayerNorm(in_features)
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, 1)          # single logit for BCE

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)                              # [B, 1]
        return x


def _convert_meta_to_hf(meta_ckpt: dict, hf_model: nn.Module) -> dict[str, torch.Tensor]:
    """
    Convert Meta DINOv3 checkpoint weights → HuggingFace DINOv3ViTModel format.

    Meta key                    →  HF key
    ─────────────────────────────────────────────────────
    cls_token                   →  embeddings.cls_token
    storage_tokens              →  embeddings.register_tokens
    mask_token  [1, D]          →  embeddings.mask_token  [1, 1, D]
    patch_embed.proj.*          →  embeddings.patch_embeddings.*
    rope_embed.periods          →  (skip — HF recomputes)
    blocks.N.norm1.*            →  model.layer.N.norm1.*
    blocks.N.attn.qkv.weight    →  model.layer.N.attention.{q,k,v}_proj.weight  (split)
    blocks.N.attn.qkv.bias      →  model.layer.N.attention.{q,v}_proj.bias       (split, k has no bias)
    blocks.N.attn.qkv.bias_mask →  (skip)
    blocks.N.attn.proj.*        →  model.layer.N.attention.o_proj.*
    blocks.N.ls1.gamma          →  model.layer.N.layer_scale1.lambda1
    blocks.N.norm2.*            →  model.layer.N.norm2.*
    blocks.N.mlp.fc1.*          →  model.layer.N.mlp.up_proj.*
    blocks.N.mlp.fc2.*          →  model.layer.N.mlp.down_proj.*
    blocks.N.ls2.gamma          →  model.layer.N.layer_scale2.lambda1
    norm.*                      →  norm.*
    """
    hf_state = {}
    skipped: list[str] = []

    # ---- Embeddings ----
    hf_state["embeddings.cls_token"] = meta_ckpt["cls_token"]
    hf_state["embeddings.register_tokens"] = meta_ckpt["storage_tokens"]
    hf_state["embeddings.mask_token"] = meta_ckpt["mask_token"].unsqueeze(1)  # [1,D] → [1,1,D]
    hf_state["embeddings.patch_embeddings.weight"] = meta_ckpt["patch_embed.proj.weight"]
    hf_state["embeddings.patch_embeddings.bias"] = meta_ckpt["patch_embed.proj.bias"]

    # ---- Final norm ----
    hf_state["norm.weight"] = meta_ckpt["norm.weight"]
    hf_state["norm.bias"] = meta_ckpt["norm.bias"]

    # ---- Transformer blocks ----
    num_layers = 12
    for i in range(num_layers):
        meta_prefix = f"blocks.{i}"
        hf_prefix = f"model.layer.{i}"

        # norm1
        hf_state[f"{hf_prefix}.norm1.weight"] = meta_ckpt[f"{meta_prefix}.norm1.weight"]
        hf_state[f"{hf_prefix}.norm1.bias"] = meta_ckpt[f"{meta_prefix}.norm1.bias"]

        # attention — split merged qkv into q, k, v
        qkv_w = meta_ckpt[f"{meta_prefix}.attn.qkv.weight"]   # [3*D, D]
        qkv_b = meta_ckpt[f"{meta_prefix}.attn.qkv.bias"]      # [3*D]
        dim = qkv_w.shape[0] // 3                               # 768
        q_w, k_w, v_w = qkv_w.chunk(3, dim=0)
        q_b, k_b, v_b = qkv_b.chunk(3, dim=0)

        hf_state[f"{hf_prefix}.attention.q_proj.weight"] = q_w
        hf_state[f"{hf_prefix}.attention.q_proj.bias"] = q_b
        hf_state[f"{hf_prefix}.attention.k_proj.weight"] = k_w
        # NOTE: HF k_proj has no bias (key_bias=False in config)
        hf_state[f"{hf_prefix}.attention.v_proj.weight"] = v_w
        hf_state[f"{hf_prefix}.attention.v_proj.bias"] = v_b

        # attention output proj
        hf_state[f"{hf_prefix}.attention.o_proj.weight"] = meta_ckpt[f"{meta_prefix}.attn.proj.weight"]
        hf_state[f"{hf_prefix}.attention.o_proj.bias"] = meta_ckpt[f"{meta_prefix}.attn.proj.bias"]

        # layer scale 1
        hf_state[f"{hf_prefix}.layer_scale1.lambda1"] = meta_ckpt[f"{meta_prefix}.ls1.gamma"]

        # norm2
        hf_state[f"{hf_prefix}.norm2.weight"] = meta_ckpt[f"{meta_prefix}.norm2.weight"]
        hf_state[f"{hf_prefix}.norm2.bias"] = meta_ckpt[f"{meta_prefix}.norm2.bias"]

        # mlp
        hf_state[f"{hf_prefix}.mlp.up_proj.weight"] = meta_ckpt[f"{meta_prefix}.mlp.fc1.weight"]
        hf_state[f"{hf_prefix}.mlp.up_proj.bias"] = meta_ckpt[f"{meta_prefix}.mlp.fc1.bias"]
        hf_state[f"{hf_prefix}.mlp.down_proj.weight"] = meta_ckpt[f"{meta_prefix}.mlp.fc2.weight"]
        hf_state[f"{hf_prefix}.mlp.down_proj.bias"] = meta_ckpt[f"{meta_prefix}.mlp.fc2.bias"]

        # layer scale 2
        hf_state[f"{hf_prefix}.layer_scale2.lambda1"] = meta_ckpt[f"{meta_prefix}.ls2.gamma"]

    # Log unmapped keys
    for k in meta_ckpt:
        # keys we intentionally skip
        if k in ("rope_embed.periods",) or "bias_mask" in k:
            skipped.append(k)
    if skipped:
        logger.info("Skipped %d Meta-specific keys: %s", len(skipped), skipped)

    return hf_state


def build_model(cfg: TrainingConfig) -> tuple[nn.Module, nn.Module]:
    """
    Returns (peft_model, classification_head).

    Supports two sources:
      1. A local .pth file (Meta official checkpoint)  — auto-converts to HF format
      2. A HuggingFace model id or local HF directory   — loads via from_pretrained

    - peft_model: DINOv3ViT wrapped with LoRA adapters (base weights frozen).
    - classification_head: freshly initialised binary MLP.
    """
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    is_meta_ckpt = cfg.model_name.endswith(".pth")

    if is_meta_ckpt:
        # ── Load Meta checkpoint and convert ────────────────────────────
        logger.info("Detected Meta checkpoint (.pth). Converting to HF format...")
        logger.info("Loading: %s", cfg.model_name)

        meta_ckpt = torch.load(cfg.model_name, map_location="cpu", weights_only=True)

        # Infer config from checkpoint shapes
        hidden_size = meta_ckpt["cls_token"].shape[-1]          # 768
        num_registers = meta_ckpt["storage_tokens"].shape[1]     # 4
        # count layers from block keys
        num_layers = sum(1 for k in meta_ckpt if k.endswith(".norm1.weight"))
        logger.info(
            " Checkpoint: hidden=%d  layers=%d  registers=%d",
            hidden_size, num_layers, num_registers,
        )

        config = DINOv3ViTConfig(
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_attention_heads=hidden_size // 64,      # ViT-B: 768/64 = 12
            intermediate_size=hidden_size * 4,           # 768*4 = 3072
            image_size=cfg.image_size,
            patch_size=16,
            num_register_tokens=num_registers,
        )
        backbone = DINOv3ViTModel(config)

        hf_state = _convert_meta_to_hf(meta_ckpt, backbone)
        missing, unexpected = backbone.load_state_dict(hf_state, strict=False)

        if missing:
            logger.warning("Missing keys: %s", missing)
        if unexpected:
            logger.warning("Unexpected keys: %s", unexpected)

        logger.info("Meta checkpoint converted and loaded successfully.")
        del meta_ckpt, hf_state

    else:
        # ── Load from HuggingFace ───────────────────────────────────────
        logger.info("Loading backbone from HuggingFace: %s", cfg.model_name)

        # Enable download progress bar
        try:
            from huggingface_hub.utils import logging as hf_logging
            hf_logging.set_verbosity_info()
            from huggingface_hub import snapshot_download
            logger.info("Syncing model files (this may take a while if downloading)...")
            local_path = snapshot_download(
                cfg.model_name,
                ignore_patterns=["*.msgpack", "*.h5", "*.ot", "*.tflite"],
            )
            logger.info("Model cached at: %s", local_path)
        except Exception:
            pass

        backbone = DINOv3ViTModel.from_pretrained(cfg.model_name)

    # ---- freeze backbone weights ----
    backbone.requires_grad_(False)

    # ---- wrap with LoRA ----
    lora_config = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.lora_target_modules),
        bias="none",
    )
    peft_backbone = get_peft_model(backbone, lora_config)

    # ---- classification head ----
    hidden_size = backbone.config.hidden_size
    head = BinaryClassificationHead(
        in_features=hidden_size,
        hidden_dim=hidden_size,
        dropout=cfg.dropout,
    )

    trainable_params = sum(p.numel() for p in peft_backbone.parameters() if p.requires_grad)
    trainable_params += sum(p.numel() for p in head.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in backbone.parameters())
    logger.info("Total backbone params:     %s", f"{total_params:,}")
    logger.info("Trainable (LoRA + head):   %s", f"{trainable_params:,}")
    logger.info("Trainable ratio:           %.4f%%", 100 * trainable_params / total_params)

    return peft_backbone, head


# ===========================================================================
# Training & Evaluation
# ===========================================================================
def extract_cls_token(backbone: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Forward the backbone and return the [CLS] token embedding.

    DINOv3ViTModel outputs a BaseModelOutput with .last_hidden_state of shape
    [B, 1+N_reg+N_patches, D].  The first token is always [CLS].

    NOTE: no @torch.no_grad() here — the caller is responsible for
    wrapping in torch.no_grad() when gradients are not needed (validation/inference).
    Training calls must keep gradients for LoRA.
    """
    out = backbone(pixel_values=images)
    return out.last_hidden_state[:, 0, :]          # [CLS] token


@torch.no_grad()
def validate(
    backbone: nn.Module,
    head: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    backbone.eval()
    head.eval()

    all_preds, all_labels = [], []
    total_loss = 0.0
    criterion = nn.BCEWithLogitsLoss()

    for images, labels in tqdm(dataloader, desc="Validating", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, dtype=torch.float32, non_blocking=True)

        feats = extract_cls_token(backbone, images)
        logits = head(feats).squeeze(-1)           # [B]
        loss = criterion(logits, labels)
        total_loss += loss.item() * images.size(0)

        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).long()
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.long().cpu().tolist())

    avg_loss = total_loss / len(dataloader.dataset)

    metrics: dict[str, float] = {
        "loss": avg_loss,
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision": precision_score(all_labels, all_preds, zero_division=0),
        "recall": recall_score(all_labels, all_preds, zero_division=0),
        "f1": f1_score(all_labels, all_preds, zero_division=0),
    }

    try:
        metrics["auc"] = roc_auc_score(all_labels, all_preds)
    except ValueError:
        metrics["auc"] = 0.0

    cm = confusion_matrix(all_labels, all_preds)
    logger.info(
        "Val  | loss=%.4f  acc=%.4f  prec=%.4f  rec=%.4f  f1=%.4f  auc=%.4f | TN=%d FP=%d FN=%d TP=%d",
        metrics["loss"], metrics["accuracy"], metrics["precision"],
        metrics["recall"], metrics["f1"], metrics["auc"],
        cm[0, 0] if cm.shape[0] > 1 else 0, cm[0, 1] if cm.shape[0] > 1 else 0,
        cm[1, 0] if cm.shape[0] > 1 else 0, cm[1, 1] if cm.shape[0] > 1 else 0,
    )
    return metrics


def save_checkpoint(
    backbone: nn.Module,
    head: nn.Module,
    cfg: TrainingConfig,
    epoch: int,
    metric: float,
    is_best: bool,
    save_dir: Path,
):
    """Save a full checkpoint (LoRA weights + head weights + config)."""
    ckpt = {
        "epoch": epoch,
        "metric": metric,
        "lora_state_dict": backbone.state_dict(),
        "head_state_dict": head.state_dict(),
        "config": cfg,
    }
    path = save_dir / f"epoch_{epoch:03d}.pt"
    torch.save(ckpt, path)
    logger.info("Checkpoint saved → %s", path)

    if is_best:
        best_path = save_dir / "best.pt"
        torch.save(ckpt, best_path)
        logger.info("Best checkpoint updated → %s (metric=%.4f)", best_path, metric)


def train(cfg: TrainingConfig):
    # ---- seed ----
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    # ---- device ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # ---- data ----
    train_loader, val_loader = build_dataloaders(cfg)

    # ---- model ----
    backbone, head = build_model(cfg)
    backbone.to(device)
    head.to(device)

    # ---- optimiser & scheduler ----
    trainable_params = list(backbone.parameters()) + list(head.parameters())
    # filter out non-trainable (just to be safe)
    trainable_params = [p for p in trainable_params if p.requires_grad]

    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    total_steps = len(train_loader) * cfg.epochs
    warmup_steps = int(total_steps * cfg.warmup_ratio)

    if cfg.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps)
    elif cfg.lr_scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    else:
        scheduler = None

    # linear warmup
    def warmup_fn(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return 1.0

    warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_fn) if warmup_steps > 0 else None

    # ---- loss ----
    pos_weight = torch.tensor([cfg.pos_weight], device=device) if cfg.pos_weight != 1.0 else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # ---- AMP scaler ----
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.fp16 and device.type == "cuda")

    # ---- output dir ----
    save_dir = Path(cfg.output_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # ---- training state ----
    best_metric = -1.0
    best_epoch = 0
    patience_counter = 0
    global_step = 0

    logger.info("=" * 60)
    logger.info("Training started — %d epochs, %d steps/epoch", cfg.epochs, len(train_loader))
    logger.info("=" * 60)

    for epoch in range(1, cfg.epochs + 1):
        # ==================================================================
        # Training phase
        # ==================================================================
        backbone.train()
        head.train()
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:3d}/{cfg.epochs}", leave=False)
        for step, (images, labels) in enumerate(pbar):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, dtype=torch.float32, non_blocking=True)

            with torch.autocast("cuda", enabled=cfg.fp16 and device.type == "cuda"):
                feats = extract_cls_token(backbone, images)
                logits = head(feats).squeeze(-1)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()

            # gradient clipping
            if cfg.grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip_norm)

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            # warmup + cosine scheduler (call AFTER optimizer.step())
            if warmup_scheduler and global_step < warmup_steps:
                warmup_scheduler.step()
            elif scheduler:
                scheduler.step()

            running_loss += loss.item()
            global_step += 1

            if (step + 1) % cfg.log_interval == 0:
                avg = running_loss / (step + 1)
                lr_now = optimizer.param_groups[0]["lr"]
                pbar.set_postfix(loss=f"{avg:.4f}", lr=f"{lr_now:.2e}")

        epoch_loss = running_loss / len(train_loader)
        logger.info("Epoch %3d  train_loss=%.4f  lr=%.2e", epoch, epoch_loss, optimizer.param_groups[0]["lr"])

        # ==================================================================
        # Validation phase
        # ==================================================================
        if epoch % cfg.val_interval == 0:
            metrics = validate(backbone, head, val_loader, device)
            current_metric = metrics["f1"]          # monitor F1 for best selection

            is_best = current_metric > best_metric
            if is_best:
                best_metric = current_metric
                best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += cfg.val_interval

            save_checkpoint(
                backbone, head, cfg,
                epoch=epoch, metric=current_metric,
                is_best=(is_best and cfg.save_best_only),
                save_dir=save_dir,
            )

            # early stopping
            if cfg.early_stop_patience > 0 and patience_counter >= cfg.early_stop_patience:
                logger.info(
                    "Early stopping after %d epochs without improvement (best f1=%.4f @ epoch %d)",
                    patience_counter, best_metric, best_epoch,
                )
                break

    logger.info("=" * 60)
    logger.info("Training finished. Best F1=%.4f at epoch %d", best_metric, best_epoch)
    logger.info("Checkpoints saved to: %s", save_dir.resolve())


# ===========================================================================
# Inference helper (for a single image or folder)
# ===========================================================================
@torch.no_grad()
def predict_image(
    backbone: nn.Module,
    head: nn.Module,
    image_path: str,
    transform,
    device: torch.device,
) -> tuple[float, int]:
    """Return (probability_of_tampered, predicted_label) for a single image."""
    backbone.eval()
    head.eval()

    from PIL import Image
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    feats = extract_cls_token(backbone, tensor)
    logit = head(feats).squeeze(-1)
    prob = torch.sigmoid(logit).item()
    pred = 1 if prob > 0.5 else 0
    return prob, pred


# ===========================================================================
# CLI
# ===========================================================================
def parse_args() -> TrainingConfig:
    parser = argparse.ArgumentParser(
        description="DINOv3 + LoRA image tampering detection (binary)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # data — JSON mode (recommended)
    parser.add_argument("--train_json", type=str, default="",
                        help="Path to training JSON file")
    parser.add_argument("--val_json", type=str, default="",
                        help="Path to validation JSON file (optional; if omitted, split from train)")
    parser.add_argument("--val_split", type=float, default=0.1,
                        help="Validation split ratio when val_json is not given")

    # data — ImageFolder mode (fallback)
    parser.add_argument("--train_dir", type=str, default="")
    parser.add_argument("--val_dir", type=str, default="")

    parser.add_argument("--image_size", type=int, default=224)

    # model
    parser.add_argument("--model_name", type=str, default="facebook/dinov3-vit7b16-pretrain-lvd1689m")
    parser.add_argument("--dropout", type=float, default=0.3)

    # LoRA
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.1)

    # training
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--lr_scheduler", type=str, default="cosine",
                        choices=["cosine", "step", "none"])
    parser.add_argument("--pos_weight", type=float, default=0.0,
                        help="BCE pos_weight for class imbalance. "
                             "0 = auto-compute from data. e.g. ~4.6 for T-SROIE")

    # output
    parser.add_argument("--output_dir", type=str, default="./checkpoints")
    parser.add_argument("--early_stop_patience", type=int, default=10)

    # misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--no_fp16", action="store_true")
    parser.add_argument("--num_workers", type=int, default=4)

    args = parser.parse_args()

    # auto-compute pos_weight if not set
    pos_weight = args.pos_weight
    if pos_weight == 0.0 and args.train_json:
        with open(args.train_json) as f:
            data = json.load(f)
        labels = [d["label"] for d in data]
        n_0 = labels.count(0)
        n_1 = labels.count(1)
        pos_weight = n_0 / max(1, n_1)
        logger.info("Auto-computed pos_weight = %.2f  (n_authentic=%d, n_tampered=%d)",
                    pos_weight, n_0, n_1)

    cfg = TrainingConfig(
        train_json=args.train_json,
        val_json=args.val_json,
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        val_split=args.val_split,
        image_size=args.image_size,
        model_name=args.model_name,
        dropout=args.dropout,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        label_smoothing=args.label_smoothing,
        lr_scheduler=args.lr_scheduler,
        output_dir=args.output_dir,
        early_stop_patience=args.early_stop_patience,
        seed=args.seed,
        fp16=args.fp16 and not args.no_fp16,
        num_workers=args.num_workers,
        pos_weight=pos_weight,
    )
    return cfg


if __name__ == "__main__":
    cfg = parse_args()
    train(cfg)
