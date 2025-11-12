import argparse
import os
import pandas as pd
from tqdm import tqdm

def main(args):
    """
    主函数，读取 Flickr8k 数据集并生成一个适用于 OpenCLIP 训练的 CSV 文件。
    输出文件的列名为 'filepath' 和 'title'。
    """
    dataset_root = args.dataset_path
    
    # 验证关键路径是否存在
    images_dir = os.path.join(dataset_root, 'Images')
    captions_file = os.path.join(dataset_root, 'captions.txt')

    print(f"数据集根目录: {dataset_root}")
    print(f"图片目录: {images_dir}")
    print(f"原始标题文件: {captions_file}")

    if not os.path.isdir(images_dir):
        print(f"错误：图片目录 '{images_dir}' 不存在。")
        return
    if not os.path.isfile(captions_file):
        print(f"错误：标题文件 '{captions_file}' 不存在。")
        return

    records = []
    
    print("\n正在读取并解析标题文件...")
    try:
        with open(captions_file, 'r', encoding='utf-8') as f:
            # --- START: 关键修改 ---
            # 跳过第一行（表头），避免将其作为数据处理
            next(f, None)
            # --- END: 关键修改 ---
            
            for line in tqdm(f, desc="处理标题"):
                line = line.strip()
                if not line or ',' not in line:
                    continue
                
                parts = line.split(',', 1)
                if len(parts) != 2:
                    print(f"警告：跳过格式不正确的行: {line}")
                    continue
                
                image_info, caption = parts
                
                image_name = image_info.split('#')[0].strip().strip('"')
                caption_text = caption.strip().strip('"')
                
                image_path = os.path.abspath(os.path.join(images_dir, image_name))
                
                records.append({'filepath': image_path, 'caption': caption_text})

    except Exception as e:
        print(f"错误：处理文件时出错: {e}")
        return

    if not records:
        print("错误：未能从标题文件中解析出任何数据。")
        return

    output_df = pd.DataFrame(records)
    
    # 将 'caption' 列重命名为 'title'
    output_df.rename(columns={'caption': 'title'}, inplace=True)
    
    # 定义输出文件为 .csv 格式
    output_csv_path = os.path.join(dataset_root, 'captions.csv')
    
    print(f"\n正在将结果保存到: {output_csv_path}")
    # 保存为 CSV 文件，使用逗号分隔
    output_df.to_csv(output_csv_path, sep=',', index=False, header=True)
    
    print("\n处理完成！")
    print(f"成功生成 {len(output_df)} 条记录。")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='将 Flickr8k 数据集格式化以供 OpenCLIP 使用。')
    parser.add_argument('--dataset_path', type=str, required=True, help='Flickr8k 数据集的根目录路径。')
    
    args = parser.parse_args()
    main(args)

