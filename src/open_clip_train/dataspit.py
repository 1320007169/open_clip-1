import pandas as pd
from sklearn.model_selection import train_test_split
import os
# --- 参数设置 ---
input_csv = "./dataset1/captions.csv"  # <--- 修改这里
output_dir = "./dataset1/"          # <--- 修改这里
val_size = 0.05  # 验证集占 5%
# ---

print(f"正在读取: {input_csv}")
df = pd.read_csv(input_csv)

train_df, val_df = train_test_split(df, test_size=val_size, random_state=42)

train_path = os.path.join(output_dir, "train_data.csv")
val_path = os.path.join(output_dir, "validation_data.csv")

print(f"正在保存训练集 ({len(train_df)} 条记录) 到: {train_path}")
train_df.to_csv(train_path, index=False)

print(f"正在保存验证集 ({len(val_df)} 条记录) 到: {val_path}")
val_df.to_csv(val_path, index=False)

print("分割完成！")