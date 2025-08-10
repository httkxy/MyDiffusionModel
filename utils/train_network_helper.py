import torch
import torch.nn as nn
import numpy as np
from tqdm.auto import tqdm

class dotdict(dict):
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

class TrainerBase(nn.Module):
    def __init__(
        self,
        epochs,
        train_loader,
        optimizer,
        device,
        **kwargs
        ):
        super().__init__()

        self.epochs = epochs
        if self.epochs is None:
            raise ValueError("请传入训练总迭代次数")
        
        self.train_loader = train_loader
        if self.train_loader is None:
            raise ValueError("请传入train_loader")

        self.optimizer = optimizer
        if self.optimizer is None:
            raise ValueError("请传入优化器类")
        
        self.device = device
        if self.device is None:
            raise ValueError("请传入运行设备类型")
        
    @staticmethod
    def save_best_model(model, path):
        torch.save(model.state_dict(), path + '/' + 'BestModel.pth')
        print("成功将此次训练模型存储在：" + str(path))
        
    def forward(self, model, *args, **kwargs):
        pass   

class SimpleDiffusionTrainer(TrainerBase):
    def __init__(self, epochs = None, train_loader = None, optimizer = None, device = None, **kwargs):
        super(SimpleDiffusionTrainer, self).__init__(epochs, train_loader, optimizer, device,**kwargs)
        if "timesteps" in kwargs.keys():
            self.timesteps = kwargs["timesteps"]
        else:
            raise ValueError("扩散模型必须提供扩散步数参数")
    
    def forward(self, model, *args, **kwargs):
        # 记录训练历史
        self.train_history = {
            'epoch_losses': [],
            'step_losses': [],
            'epochs': self.epochs,
            'timesteps': self.timesteps
        }
        
        for i in range(self.epochs):
            epoch_losses = []
            loop = tqdm(enumerate(self.train_loader), total = len(self.train_loader))
            for step, (features, labels) in loop:
                batch_size = features.shape[0]

                t = torch.randint(0, self.timesteps, (batch_size,), device = self.device).long()

                loss = model(mode = "train", x_start = features.to(self.device), t = t, loss_type = "huber")
                loss_value = loss.item()
                epoch_losses.append(loss_value)
                self.train_history['step_losses'].append(loss_value)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                loop.set_description(f'Epoch [{i+1}/{self.epochs}]')
                loop.set_postfix(loss = loss_value)

            # 记录每个epoch的平均loss
            avg_epoch_loss = sum(epoch_losses) / len(epoch_losses)
            self.train_history['epoch_losses'].append(avg_epoch_loss)
            print(f"Epoch {i+1}/{self.epochs} - Average Loss: {avg_epoch_loss:.6f}")

        if "model_save_path" in kwargs.keys():
            self.save_best_model(model = model, path = kwargs["model_save_path"])

        return model

