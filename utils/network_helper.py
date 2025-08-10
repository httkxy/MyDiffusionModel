import torch
from torch import nn
import numpy as np
import math
from inspect import isfunction
from einops.layers.torch import Rearrange
from torchvision.transforms import Compose, Lambda, ToPILImage
import torch.nn.functional as F
from tqdm.auto import tqdm

def exists(x):
    return x is not None

def default(val, d):
    """
    目的是提供一个简单的机制来获取给定变量的默认值
    如果val值存在 直接返回；如果不存在 用 d 函数提供的默认值
    如果 d 不是函数，返回 d
    """
    if exists(val):
        return val
    return d() if isfunction(d) else d

def num_to_groups(num, divisor):
    groups = num // divisor
    remainder = num % divisor
    arr = [divisor] * groups
    if remainder > 0:
        arr.append(remainder)
    return arr

class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
    
    def forward(self, x, *args, **kwargs):
        """
        *args, **kwargs是为了兼容fn接收多个参数的情况
        """
        return self.fn(x, *args, **kwargs) + x

def Upsample(dim, dim_out = None):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode = "nearest"),
        nn.Conv2d(dim, default(dim_out, dim), kernel_size=3, padding=1),
    )

def Downsample(dim, dim_out = None):
    return nn.Sequential(
        Rearrange("b c (h p1) (w p2) -> b (c p1 p2) h w", p1 = 2, p2 = 2),
        nn.Conv2d(dim * 4, default(dim_out, dim), 1),
    )

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    
    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim = -1)
        return embeddings
    
def extract(a, t, x_shape):
    """
    t 是索引 a是张量 返回t张量中每个索引对应 a 张量中的元素
    out[i] = a[t[i]]
    """
    batch_size = t.shape[0]
    # 要求 a 与 t 在同一设备上
    out = a.gather(-1, t)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)

def create_reverse_transform(channels=1):
    """创建适合不同通道数的反变换"""
    if channels == 1:
        return Compose([
            Lambda(lambda t : (t + 1) / 2),  # 从[-1,1]转到[0,1]
            Lambda(lambda t : torch.clamp(t, 0, 1)),
            Lambda(lambda t : t.permute(1, 2, 0)), # CHW -> HWC
            Lambda(lambda t : t * 255.),
            Lambda(lambda t : t.numpy().astype(np.uint8)),
            Lambda(lambda t : t.squeeze(-1) if t.shape[-1] == 1 else t),  # 去掉单通道维度
            ToPILImage(mode='L'),  # 灰度模式
        ])
    else:
        return Compose([
            Lambda(lambda t : (t + 1) / 2),  # 从[-1,1]转到[0,1]
            Lambda(lambda t : torch.clamp(t, 0, 1)),
            Lambda(lambda t : t.permute(1, 2, 0)), # CHW -> HWC
            Lambda(lambda t : t * 255.),
            Lambda(lambda t : t.numpy().astype(np.uint8)),
            ToPILImage(mode='RGB'),  # RGB模式
        ])

# 默认的反变换（为了向后兼容）
reverse_transform = create_reverse_transform(1)