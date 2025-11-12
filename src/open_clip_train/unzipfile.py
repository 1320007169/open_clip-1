import torch
# 检查是否有可用的GPU  
if torch.cuda.is_available():  
    print("CUDA is available! Training on GPU ...")  
    print('GPU:', torch.cuda.get_device_name(0))  
else:  
    print("CUDA is not available. Training on CPU ...")