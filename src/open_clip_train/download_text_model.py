from huggingface_hub import snapshot_download

p = snapshot_download(
    repo_id="IDEA-CCNL/Mengzi-Clinical-BERT",
    cache_dir="/data1/lh/open-clip/open_clip-1/src/open_clip_train/cache"   # 修改下载缓存目录
)

print(p)
