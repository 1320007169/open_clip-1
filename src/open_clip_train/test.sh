#!/bin/bash

# --- 1. 修改这里的路径 ---
# 你的验证集 (或你想用来测试的数据集)
# 注意：这里我们使用你训练脚本中指定的 val-data 路径
VAL_METADATA="/data1/lh/svs_preprocessing/train.csv" 

# !!! 关键：修改为你训练好的 .pt 权重文件的【绝对路径】!!!
# 根据你的训练脚本，它可能在 "WSI-Features-Aggregation-Mean-with-transformer-block-split" 文件夹中
CHECKPOINT_PATH="/data1/lh/open-clip/open_clip-1/src/open_clip_train/logs/WSI-Features-Aggregation-Mean—with-transformer-block-split-1/checkpoints/epoch_20.pt"

# 为这次“评估运行”起一个新名字
LOG_NAME="WSI-Features-EVALUATION-Run-test-top5-10"
# ---

# --- 2. 保持模型和数据配置与训练时一致 ---
DATASET_TYPE="wsi_features"
# 使用你训练时的模型架构，确保是正确的
# 这里需要根据训练时使用的模型来配置
MODEL_ARCH="ViT-L-16"  # 用你训练时指定的模型架构
FEATURE_DIR_KEY="originPath"
CAPTION_KEY="TBLB组织病理"
CACHE_DIR="/data1/lh/open-clip/open_clip-1/src/open_clip_train/vit-l-16/.cache"
# ---

echo "--- 开始评估 ---"
echo "加载权重: $CHECKPOINT_PATH"
echo "测试数据: $VAL_METADATA"

# 使用 --master_port 指定一个新端口，避免与正在运行的训练冲突
torchrun --nproc_per_node=1 --master_port=29511 -m main \
    --val-data="$VAL_METADATA" \
    --resume="$CHECKPOINT_PATH" \
    --pretrained "" \
    --model "$MODEL_ARCH" \
    --dataset-type "$DATASET_TYPE" \
    --csv-separator "," \
    --csv-img-key "$FEATURE_DIR_KEY" \
    --csv-caption-key "$CAPTION_KEY" \
    --name "$LOG_NAME" \
    --report-to tensorboard \
    --batch-size=16 \
    --workers=8 \
    --val-frequency 1 \
    --zeroshot-frequency 1 \
    --cache-dir="$CACHE_DIR"
    # --- 注意：没有 --train-data, --lr, --epochs, --warmup, --save-frequency ---
