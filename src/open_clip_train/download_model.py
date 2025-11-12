from transformers import AutoImageProcessor, AutoModel

model_dir = "/data1/lh/open-clip/open_clip-1/cache/"

processor = AutoImageProcessor.from_pretrained(
    "facebook/dinov3-vitb16-pretrain-lvd1689m",
    cache_dir=model_dir,           # ✅ 指定下载路径
    trust_remote_code=True
)

model = AutoModel.from_pretrained(
    "facebook/dinov3-vitb16-pretrain-lvd1689m",
    cache_dir=model_dir,           # ✅ 同样指定
    trust_remote_code=True
)
