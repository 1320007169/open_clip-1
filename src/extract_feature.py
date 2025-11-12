import torch
from transformers import AutoImageProcessor, AutoModel
from PIL import Image
import os
import numpy as np
from tqdm import tqdm
import argparse
from torch.utils.data import Dataset, DataLoader

# --- 1. 自定义数据集类 (无需修改) ---
# 这个类非常适合用来处理单个文件夹内的图片
class ImageDataset(Dataset):
    """一个简单的数据集类，用于从文件夹加载图片。"""
    def __init__(self, image_dir):
        self.image_dir = image_dir
        self.image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.image_files[idx])
        try:
            image = Image.open(img_path).convert('RGB')
            return image, self.image_files[idx]
        except Exception as e:
            # 如果图片损坏或无法读取，打印警告并返回 None
            print(f"\n警告: 无法读取图片 {img_path}. 跳过. 错误: {e}")
            return None, None

# --- 2. 主函数 (已重构) ---
def main(args):
    """主执行函数，现在可以遍历 WSI 子文件夹。"""
    print("--- 开始特征提取 ---")
    print(f"模型路径: {args.model_path}")
    print(f"输入根目录: {args.input_root}")
    print(f"输出根目录: {args.output_root}")
    print(f"设备: {args.device}")

    # --- 加载本地模型和预处理器 ---
    try:
        device = torch.device(args.device)
        processor = AutoImageProcessor.from_pretrained(args.model_path)
        #processor = AutoImageProcessor.from_pretrained(args.model_path)

# 🔥 关键：关闭自动 resize / crop
        # processor.do_resize = False
        # processor.do_center_crop = False
        # processor.size = None

        model = AutoModel.from_pretrained(args.model_path).to(device)
        model.eval()
        print("模型加载成功。")
    except Exception as e:
        print(f"错误：无法从 '{args.model_path}' 加载模型。")
        print(e)
        return

    # --- 寻找所有 WSI 子文件夹 ---
    wsi_dirs = [d for d in os.listdir(args.input_root) if os.path.isdir(os.path.join(args.input_root, d))]
    if not wsi_dirs:
        print(f"错误: 在 '{args.input_root}' 目录中没有找到任何 WSI 子文件夹。")
        return
        
    print(f"找到了 {len(wsi_dirs)} 个 WSI 文件夹进行处理。")

    # --- 逐个处理每个 WSI 文件夹 ---
    qwer=0
    for wsi_dir_name in tqdm(wsi_dirs, desc="处理 WSI 文件夹"):
        input_wsi_path = os.path.join(args.input_root, wsi_dir_name)
        output_wsi_path = os.path.join(args.output_root, wsi_dir_name)

        # 确保输出子目录存在
        os.makedirs(output_wsi_path, exist_ok=True)

        # 为当前 WSI 创建数据集和数据加载器
        dataset = ImageDataset(input_wsi_path)
        if len(dataset) == 0:
            print(f"警告: 文件夹 '{input_wsi_path}' 中没有找到图片，跳过。")
            continue
            
        def collate_fn(batch):
            # 过滤掉读取失败的图片 (返回值为 None)
            batch = [b for b in batch if b[0] is not None]
            if not batch:
                return None, None
            images, filenames = zip(*batch)
            return list(images), list(filenames)

        data_loader = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=False, 
            num_workers=args.workers, collate_fn=collate_fn
        )

        # 为当前 WSI 提取并保存特征
        with torch.no_grad():
            for images, filenames in tqdm(data_loader, desc=f"提取特征 ({wsi_dir_name})", leave=False):
                if not images: continue
                try:
                    inputs = processor(images=images, return_tensors="pt").to(device)
                    outputs = model(**inputs)
                    features = outputs.pooler_output.cpu().numpy()
                    
                    for i, filename in enumerate(filenames):
                        base_name = os.path.splitext(filename)[0]
                        output_path = os.path.join(output_wsi_path, f"{base_name}.npy")
                        np.save(output_path, features[i])

                except Exception as e:
                    print(f"\n警告：处理批次时发生错误: {e}")
                    continue

    print("\n--- 特征提取完成 ---")
    print(f"所有特征已保存到: {args.output_root}")

# --- 3. 命令行参数解析 (已更新) ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="使用 DINOv3 从嵌套文件夹结构中离线提取图像特征。")
    
    parser.add_argument(
        "--input_root", type=str, required=True, 
        help="包含多个 WSI 子文件夹的根目录路径。"
    )
    parser.add_argument(
        "--output_root", type=str, required=True, 
        help="用于保存特征文件的根目录，将保持与输入相同的子文件夹结构。"
    )
    parser.add_argument(
        "--model_path", type=str, required=True, 
        help="包含 DINOv3 模型文件的本地文件夹绝对路径。"
    )
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", 
        help="运行设备，例如 'cuda' 或 'cpu'。"
    )
    parser.add_argument("--batch_size", type=int, default=32, help="批次大小。")
    parser.add_argument("--workers", type=int, default=4, help="数据加载器的工作进程数。")

    args = parser.parse_args()
    main(args)

