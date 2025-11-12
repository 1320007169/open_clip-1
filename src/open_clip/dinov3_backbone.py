
from typing import Optional, Union
import torch
import torch.nn as nn
from functools import partial
from typing import Optional

# --- 2. 添加 DINOv3 所需的 transformers 导入 ---

from transformers import AutoImageProcessor, AutoModel

class _Dinov3Wrapper(nn.Module):
    """
    一个小型包装器，用于加载 HuggingFace AutoModel 并匹配 CLIP 的输出维度 (embed_dim)。
    增加了灵活的层冻结功能。
    """
    def __init__(self, model_name: str, embed_dim: int, freeze_layers: Optional[Union[bool, int]] = None):
        super().__init__()
        if AutoModel is None:
            raise ImportError("transformers 库未成功导入。")

        # 1. 加载 DINOv3 预训练模型
        print(f"正在加载 HuggingFace 模型: {model_name}")
        self.model = AutoModel.from_pretrained(model_name)
        self.prcessor = AutoImageProcessor.from_pretrained(model_name)
        print("模型加载完毕。")

        # 2. 实现冻结逻辑
        if freeze_layers is not None:
            # 首先冻结所有参数
            for param in self.model.parameters():
                param.requires_grad = False
            
            if isinstance(freeze_layers, bool) and freeze_layers:
                print("已冻结视觉模型的所有层。")
            elif isinstance(freeze_layers, int) and freeze_layers > 0:
                # 只解冻最后 N 个 Transformer 层、embeddings、layernorm 和 pooler
                # 注意：这个路径 '.encoder.layer' 适用于 ViT 类的模型
                if hasattr(self.model, 'encoder') and hasattr(self.model.encoder, 'layer'):
                    num_layers = len(self.model.encoder.layer)
                    layers_to_train = min(freeze_layers, num_layers)
                    
                    print(f"视觉模型总共有 {num_layers} 个 Transformer 层。")
                    print(f"将解冻最后 {layers_to_train} 层以及 embeddings, layernorm, pooler 进行训练。")

                    # 解冻最后 N 层
                    for i in range(num_layers - layers_to_train, num_layers):
                        for param in self.model.encoder.layer[i].parameters():
                            param.requires_grad = True
                    
                    # 同时解冻 embedding 层, 最终的 layernorm 和 pooler
                    if hasattr(self.model, 'embeddings'):
                        for param in self.model.embeddings.parameters():
                            param.requires_grad = True
                    if hasattr(self.model, 'layernorm'):
                        for param in self.model.layernorm.parameters():
                            param.requires_grad = True
                    if hasattr(self.model, 'pooler'):
                        for param in self.model.pooler.parameters():
                            param.requires_grad = True
                else:
                    print("警告: 模型结构不符合预期的 ViT 结构，无法按层解冻。将冻结所有层。")

            else:
                 print("`freeze_layers` 参数无效，所有视觉模型层都将参与训练。")
                 for param in self.model.parameters():
                    param.requires_grad = True
        else:
            print("所有视觉模型层都将参与训练。")

        # 3. 获取模型的原生特征维度
        input_dim = self.model.config.hidden_size

        # 4. 创建一个投影层 (proj) 来匹配 CLIP 的 embed_dim
        # 这个投影层永远是可训练的
        if input_dim == embed_dim:
            self.proj = nn.Identity()
        else:
            self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, image: torch.Tensor):
        # HuggingFace 模型通常期望输入字段为 'pixel_values'
        # outputs 是一个 BaseModelOutputWithPooling 对象
        outputs = self.model(pixel_values=image)
        
        # 我们使用 pooler_output，这是 [CLS] token 经过线性层和 Tanh 激活后的输出
        pooled_features = outputs.pooler_output
        
        # 应用投影层
        projected_features = self.proj(pooled_features)
        
        return projected_features