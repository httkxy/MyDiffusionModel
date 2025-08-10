import os
import numpy as np
import torchvision
import torch
import torchvision.transforms as transforms
from torch.optim import Adam
import matplotlib.pyplot as plt
from PIL import Image
from utils.network_helper import *

from noisePredictModels.Unet.UNet import Unet
from utils.train_network_helper import SimpleDiffusionTrainer
from diffusionModels.simpleDiffusion.simpleDiffusion import DiffusionModel


# 数据集配置 - 可以轻松切换不同数据集
DATASET_CONFIG = {
    'fashion_mnist': {
        'dataset_class': torchvision.datasets.FashionMNIST,
        'dataset_path': "./dataset/fashion/raw/",
        'image_size': 28,
        'channels': 1,
        'download': True,
        'resize_needed': False,
    },
    'cifar10': {
        'dataset_class': torchvision.datasets.CIFAR10,
        'dataset_path': "./dataset/cifar10/",
        'image_size': 32,
        'channels': 3,
        'download': False,
        'resize_needed': False,
    },
    'cifar100': {
        'dataset_class': torchvision.datasets.CIFAR100,
        'dataset_path': "./dataset/cifar100/",
        'image_size': 32,
        'channels': 3,
        'download': False,
        'resize_needed': False,
    },
    'celeba': {
        'dataset_class': torchvision.datasets.CelebA,
        'dataset_path': "./dataset/celeba/",
        'image_size': 64,
        'channels': 3,
        'download': False,  # CelebA需要手动下载
        'resize_needed': True,
    },
    'stl10': {
        'dataset_class': torchvision.datasets.STL10,
        'dataset_path': "./dataset/stl10/",
        'image_size': 96,
        'channels': 3,
        'download': True,
        'resize_needed': False,
    }
}

# 选择数据集 - 修改这里来切换数据集
CURRENT_DATASET = 'cifar10'  # 可选: fashion_mnist, cifar10, cifar100, celeba, stl10

print(f"🎯 使用数据集: {CURRENT_DATASET}")
config = DATASET_CONFIG[CURRENT_DATASET]

image_size = config['image_size']
channels = config['channels']

# 创建数据变换
if config['resize_needed']:
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * channels, (0.5,) * channels)  # 归一化到[-1,1]
    ])
else:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * channels, (0.5,) * channels)  # 归一化到[-1,1]
    ])

# 加载数据集
try:
    if CURRENT_DATASET == 'celeba':
        dataset = config['dataset_class'](
            root=config['dataset_path'],
            split='train',
            transform=transform,
            download=config['download']
        )
    elif CURRENT_DATASET == 'stl10':
        dataset = config['dataset_class'](
            root=config['dataset_path'],
            split='unlabeled',  # STL10的无标签数据更多
            transform=transform,
            download=config['download']
        )
    else:
        dataset = config['dataset_class'](
            root=config['dataset_path'],
            train=True,
            transform=transform,
            download=config['download']
        )
    
    print(f"✅ 成功加载数据集: {len(dataset)} 张图像")
    
except Exception as e:
    print(f"❌ 数据集加载失败: {e}")
    print("💡 如果是CelebA，请先手动下载数据集")
    print("💡 如果网络问题，请检查网络连接或设置download=False")
    exit(1)
batch_size = 128

data_loader = torch.utils.data.DataLoader(dataset,
                                          batch_size=batch_size,
                                          shuffle=True,
                                          num_workers=0)


device = "cuda" if torch.cuda.is_available() else "cpu"
dim_mults = (1, 2, 4,)

denoise_model = Unet(
    dim=image_size,
    channels=channels,
    dim_mults=dim_mults
)

timesteps = 1000
schedule_name = "linear_beta_schedule"
DDPM = DiffusionModel(schedule_name=schedule_name,
                      timesteps=timesteps,
                      beta_start=0.0001,
                      beta_end=0.02,
                      denoise_model=denoise_model).to(device)

optimizer = Adam(DDPM.parameters(), lr=1e-3)
epochs = 20

Trainer = SimpleDiffusionTrainer(epochs=epochs,
                                 train_loader=data_loader,
                                 optimizer=optimizer,
                                 device=device,
                                 timesteps=timesteps)

# 训练参数设置
root_path = "./saved_train_models"
setting = "dataset{}_imageSize{}_channels{}_dimMults{}_timeSteps{}_scheduleName{}".format(CURRENT_DATASET, image_size, channels, dim_mults, timesteps, schedule_name)

saved_path = os.path.join(root_path, setting)
if not os.path.exists(saved_path):
    os.makedirs(saved_path)


# 训练好的模型加载，如果模型是已经训练好的，则可以将下面两行代码取消注释
# best_model_path = saved_path + '/' + 'BestModel.pth'
#DDPM.load_state_dict(torch.load(best_model_path))

# 如果模型已经训练好则注释下面这行代码，反之则注释上面两行代码
DDPM = Trainer(DDPM, model_save_path=saved_path)

# 定义要保存的去噪步骤
denoising_steps = [999, 800, 600, 400, 200, 0]  # 注意：步骤从999开始（因为范围是0-999）
print(f"🎬 开始生成去噪过程可视化，保存步骤: {denoising_steps}")

# 采样并保存中间步骤
samples_result = DDPM(mode="generate", 
                     image_size=image_size, 
                     batch_size=4,  # 生成4张图像用于展示
                     channels=channels,
                     save_intermediate_steps=denoising_steps)

# 解析返回结果
if isinstance(samples_result, tuple):
    final_samples, intermediate_samples = samples_result
    final_batch = final_samples[-1]
else:
    final_batch = samples_result[-1]
    intermediate_samples = {}

print(f"✅ 采样完成！生成了 {len(final_batch)} 张图像")

# 创建适合当前数据集的反变换
reverse_transform = create_reverse_transform(channels)
print(f"🔧 使用 {channels} 通道反变换")

def create_denoising_process_grid(intermediate_imgs, final_imgs, steps, save_path, num_samples=4):
    """创建去噪过程的网格图"""
    
    # 确保不超过可用样本数
    num_samples = min(num_samples, len(final_imgs))
    
    fig, axes = plt.subplots(num_samples, len(steps), figsize=(len(steps) * 3, num_samples * 3))
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for sample_idx in range(num_samples):
        for step_idx, step in enumerate(steps):
            ax = axes[sample_idx, step_idx]
            
            # 获取对应步骤的图像
            if step in intermediate_imgs:
                img_data = intermediate_imgs[step][sample_idx]
            elif step == 0:  # 最终结果
                img_data = final_imgs[sample_idx]
            else:
                # 如果某个步骤没有数据，显示空白
                ax.axis('off')
                ax.text(0.5, 0.5, f'Step {step}\nNo data', ha='center', va='center', transform=ax.transAxes)
                continue
            
            # 处理图像数据
            if isinstance(img_data, np.ndarray):
                if img_data.ndim == 1:
                    img_tensor = torch.from_numpy(img_data.reshape(channels, image_size, image_size))
                else:
                    img_tensor = torch.from_numpy(img_data)
            else:
                img_tensor = img_data
                
            # 转换为PIL图像然后转为numpy用于显示
            try:
                pil_img = reverse_transform(img_tensor)
                img_array = np.array(pil_img)
                
                # 显示图像
                if channels == 1:
                    ax.imshow(img_array, cmap='gray')
                else:
                    ax.imshow(img_array)
                    
                ax.set_title(f'Step {step}', fontsize=10)
                ax.axis('off')
                
            except Exception as e:
                ax.axis('off')
                ax.text(0.5, 0.5, f'Step {step}\nError: {str(e)[:20]}...', ha='center', va='center', transform=ax.transAxes, fontsize=8)
    
    plt.suptitle('Denoising Process Visualization', fontsize=16, y=0.98)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"🖼️  去噪过程网格图已保存: {save_path}")

# 创建输出目录
output_dir = "./denoising_visualization"
os.makedirs(output_dir, exist_ok=True)

# 保存单独的中间步骤图像
print(f"💾 保存中间步骤图像到: {output_dir}")
for step in denoising_steps:
    step_dir = os.path.join(output_dir, f"step_{step:04d}")
    os.makedirs(step_dir, exist_ok=True)
    
    if step in intermediate_samples:
        step_imgs = intermediate_samples[step]
        for idx, img_array in enumerate(step_imgs):
            # 处理图像数据
            if isinstance(img_array, np.ndarray):
                if img_array.ndim == 1:
                    img_tensor = torch.from_numpy(img_array.reshape(channels, image_size, image_size))
                else:
                    img_tensor = torch.from_numpy(img_array)
            else:
                img_tensor = img_array
            
            # 保存图像
            try:
                image = reverse_transform(img_tensor)
                image.save(os.path.join(step_dir, f"sample_{idx:03d}.png"))
            except Exception as e:
                print(f"⚠️  保存步骤 {step} 图像 {idx} 时出错: {e}")

# 保存最终结果
final_dir = os.path.join(output_dir, "final_results")
os.makedirs(final_dir, exist_ok=True)
for idx, img_array in enumerate(final_batch):
    if isinstance(img_array, np.ndarray):
        if img_array.ndim == 1:
            img_tensor = torch.from_numpy(img_array.reshape(channels, image_size, image_size))
        else:
            img_tensor = torch.from_numpy(img_array)
    else:
        img_tensor = img_array
    
    try:
        image = reverse_transform(img_tensor)
        image.save(os.path.join(final_dir, f"final_{idx:03d}.png"))
    except Exception as e:
        print(f"⚠️  保存最终图像 {idx} 时出错: {e}")

# 创建去噪过程的组合网格图
if intermediate_samples:
    grid_path = os.path.join(output_dir, "denoising_process_grid.png")
    create_denoising_process_grid(intermediate_samples, final_batch, denoising_steps, grid_path)

print(f"✅ 去噪过程可视化完成！")
print(f"📂 所有文件保存在: {os.path.abspath(output_dir)}")
print(f"🎯 主要文件:")
print(f"   - 去噪过程网格图: denoising_process_grid.png")
print(f"   - 各步骤图像文件夹: step_xxxx/")
print(f"   - 最终结果: final_results/")