import shutil

# 要压缩的文件夹路径
folder_path = './src'

# 输出压缩文件的路径（不带扩展名）
output_path = './beifen1'

# 创建 zip 文件
shutil.make_archive(output_path, 'zip', folder_path)

print("压缩完成:", output_path + '.zip')
