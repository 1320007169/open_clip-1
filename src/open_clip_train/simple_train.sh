# # 推荐使用 torchrun 启动
# CACHE_DIR="/data1/lh/open-clip/open_clip-1/.cache"
# export TRANSFORMERS_OFFLINE=1
# torchrun --nproc_per_node=1 --master_port=29501 -m main \
#     --save-frequency 1 \
#     --report-to tensorboard \
#     --train-data="./dataset1/train_data.csv" \
#     --val-data="./dataset1/validation_data.csv" \
#     --csv-img-key filepath \
#     --csv-caption-key title \
#     --csv-separator "," \
#     --warmup 200 \
#     --batch-size=64 \
#     --lr=1e-5 \
#     --wd=0.1 \
#     --epochs=10 \
#     --workers=8 \
#     --model ViT-B-16 \
#     --force-vision-dinov3-model "facebook/dinov3-vitb16-pretrain-lvd1689m" \
#     --force-vision-dinov3-freeze True \
#     --name "Flickr8k-DinoV3-Finetune-Test4" \
#     --cache-dir="/data1/lh/open-clip/open_clip-1/.cache/" \
    
#     #--pretrained openai

#!/bin/bash
MODEL_CONFIG_PATH="open-clip/open_clip-1/src/open_clip_train/vit-l-16 copy/open_clip_config.json"
# 使用 torchrun 启动
torchrun --nproc_per_node=1 --master_port=29506 -m main \
    --train-data="/data1/lh/svs_preprocessing/translated_train_512.csv" \
    --csv-separator "," \
    --csv-img-key "originPath" \
    --csv-caption-key "TBLB组织病理" \
    --dataset-type "wsi_features" \
    --model ViT-L-16 \
    --warmup 200 \
    --batch-size=16 \
    --lr=1e-5 \
    --wd=0.1 \
    --epochs=20 \
    --workers=8 \
    --name "WSI-Features-Aggregation-Mean—with-transformer-block-split-en-512px-1" \
    --report-to tensorboard \
    --save-frequency 5 \
    --zeroshot-frequency 1  \
    --val-data="/data1/lh/svs_preprocessing/translated_val_512.csv" \
    --cache-dir="//data1/lh/open-clip/open_clip-1/src/open_clip_train/vit-l-16/.cache" \
    #--model "hf-hub:emilyalsentzer/Bio_ClinicalBERT"\
    #--model "hf-hub:timm/ViT-B-16-SigLIP-256"
    # --log-every-n-steps 1
    # 注意: 移除了 --use-precomputed-vision (由 dataset-type 自动触发)
    # 移除了 --force-vision..., --pretrained, --cache-dir