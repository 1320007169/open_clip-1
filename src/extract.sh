python extract_feature.py \
    --input_root "/data1/lh/svs_preprocessing/outputs/preprocessing/output" \
    --output_root "/data1/lh/svs_preprocessing/features/" \
    --model_path "/data1/lh/open-clip/open_clip-1/cache/models--facebook--dinov3-vitb16-pretrain-lvd1689m/snapshots/5931719e67bbdb9737e363e781fb0c67687896bc"\
    --device "cuda" \
    --batch_size 64 \
    --workers 8