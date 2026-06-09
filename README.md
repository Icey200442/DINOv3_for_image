# DINOv3 图像篡改检测

基于 **DINOv3 ViT** 骨干网络 + **LoRA** 微调的图像篡改二分类检测。

## 架构

```
DINOv3 ViT Backbone（冻结）
    ├── Attn Block 1..12 ── LoRA(q_proj, v_proj)  ← 可训练
    │
    ▼  [CLS] token
分类头（可训练）
    ├── LayerNorm → Linear → GELU → Dropout → Linear(1)
    ▼
  logit → sigmoid → P(篡改)
```

| 组件 | 参数量 |
|------|--------|
| Backbone (ViT-B) | 85.96M（冻结） |
| LoRA + 分类头 | 0.89M（可训练） |
| 可训练比例 | ~1.03% |

## 特性

- **任意尺寸输入**：DINOv3 使用 RoPE 旋转位置编码，天然支持不同分辨率，无需位置编码插值
- **参数高效**：仅训练 ~1% 的参数，3090 单卡即可训练
- **保持宽高比**：预处理短边缩放 + batch 内动态 padding，不裁切不拉伸

## 安装

```bash
pip install -r requirements.txt
```

需要 Python ≥ 3.10，CUDA GPU。

## 数据格式

JSON 文件，每行一个样本：

```json
[
    {"path": "/absolute/path/to/image.jpg", "label": 0},
    {"path": "/absolute/path/to/image.jpg", "label": 1}
]
```

- `label`: `0` = 真实, `1` = 篡改

## 模型权重

本项目采用的本地下载的权重

## 训练

### 从训练集自动切验证集

```bash
python train.py \
    --model_name ./ctp/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth \
    --train_json /path/to/train.json \
    --val_split 0.1 \
    --epochs 30 \
    --batch_size 16 \
    --lr 1e-4 \
    --output_dir ./checkpoints
```

### 指定独立验证集

```bash
python train.py \
    --model_name ./ctp/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth \
    --train_json /path/to/train.json \
    --val_json /path/to/val.json \
    --epochs 30 \
    --batch_size 16 \
    --lr 1e-4 \
    --output_dir ./checkpoints
```

### 主要参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model_name` | — | `.pth` 文件路径 |
| `--train_json` | — | 训练集 JSON 路径 |
| `--val_json` | — | 验证集 JSON 路径（可选） |
| `--val_split` | `0.1` | 无 val_json 时从训练集切分的比例 |
| `--image_size` | `224` | 图片短边目标尺寸 |
| `--epochs` | `30` | 训练轮数 |
| `--batch_size` | `32` | 批次大小 |
| `--lr` | `1e-3` | 学习率（小数据集建议 `1e-4`） |
| `--dropout` | `0.3` | 分类头 dropout |
| `--lora_r` | `8` | LoRA 秩 |
| `--pos_weight` | 自动 | BCE 正类权重（0 = 自动根据数据计算） |
| `--output_dir` | `./checkpoints` | 模型保存路径 |
| `--early_stop_patience` | `10` | 早停耐心值 |

## 推理

### 单张图片

```bash
python test.py \
    --checkpoint ./checkpoints/best.pt \
    --image /path/to/image.jpg
```

### JSON 文件（有标签时输出完整指标）

```bash
python test.py \
    --checkpoint ./checkpoints/best.pt \
    --json /path/to/test.json
```

输出准确率、精确率、召回率、F1、AUC 及混淆矩阵。

### 整个文件夹

```bash
python test.py \
    --checkpoint ./checkpoints/best.pt \
    --folder /path/to/images/ \
    --output_csv results.csv
```

## Checkpoint 格式

保存的 `.pt` 文件包含：

| 字段 | 内容 |
|------|------|
| `lora_state_dict` | LoRA 适配器权重 |
| `head_state_dict` | 分类头权重 |
| `config` | 完整训练配置 |
| `epoch` | 训练轮次 |
| `metric` | 验证集 F1 分数 |
