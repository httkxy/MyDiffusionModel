from utils.network_helper import *
from diffusionModels.simpleDiffusion.varianceSchedule import VarianceSchedule

class DiffusionModel(nn.Module):
    def __init__(self, schedule_name = "linear_beta_schedule", timesteps = 1000, beta_start = 0.0001, beta_end = 0.02, denoise_model = None):
        super().__init__()

        self.denoise_model = denoise_model

        # 生成 beta
        variance_schedule_func = VarianceSchedule(schedule_name=schedule_name, beta_start=beta_start, beta_end = beta_end)
        self.timesteps = timesteps
        betas = variance_schedule_func(timesteps)
        self.register_buffer("betas", betas)

        # define alphas
        self.register_buffer("alphas", 1. - self.betas)
        self.register_buffer("alphas_cumprob", torch.cumprod(self.alphas, dim = 0))
        self.register_buffer("alphas_cumprob_prev", F.pad(self.alphas_cumprob[:-1], (1, 0), value=1.0))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / self.alphas))

        # calculations for diffusion q(x_t | x_{t-1}) and others
        # x_t  = sqrt(alphas_cumprod)*x_0 + sqrt(1 - alphas_cumprod)*z_t
        self.register_buffer("sqrt_alphas_cumprob", torch.sqrt(self.alphas_cumprob))
        self.register_buffer("sqrt_one_minus_alphas_cumprob", torch.sqrt(1.0 - self.alphas_cumprob))

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        # 这里用的不是简化后的方差而是算出来的
        self.register_buffer("posterior_variance", self.betas * (1. - self.alphas_cumprob_prev) / (1. - self.alphas_cumprob))
    
    def q_sample(self, x_start, t, noise = None):
        # 前向扩散过程
        # x_t  = sqrt(alphas_cumprod)*x_0 + sqrt(1 - alphas_cumprod)*z_t
        # z_t is noise
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alpha_cumprob_t = extract(self.sqrt_alphas_cumprob, t, x_start.shape)
        sqrt_one_minus_alpha_cumprob_t = extract(self.sqrt_one_minus_alphas_cumprob, t, x_start.shape)

        return sqrt_alpha_cumprob_t * x_start + sqrt_one_minus_alpha_cumprob_t * noise
    
    def compute_loss(self, x_start, t, noise = None, loss_type = "l1"):
        if noise is None:
            noise = torch.randn_like(x_start)
        
        x_noisy = self.q_sample(x_start=x_start, t=t, noise = noise)
        predicted_noise = self.denoise_model(x_noisy, t)

        if loss_type == 'l1':
            loss = F.l1_loss(noise, predicted_noise)
        elif loss_type == 'l2':
            loss = F.mse_loss(noise, predicted_noise)
        elif loss_type == "huber":
            loss = F.smooth_l1_loss(noise, predicted_noise)
        else:
            raise NotImplementedError()
        return loss
    
    @torch.no_grad()
    def p_sample(self, x, t, t_index):
        """
        一次去噪迭代过程
        """
        betas_t = extract(self.betas, t, x.shape)
        sqrt_one_minus_alphas_cumprob_t = extract(self.sqrt_one_minus_alphas_cumprob, t, x.shape)
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, x.shape)

        model_mean = sqrt_recip_alphas_t * (x - betas_t * self.denoise_model(x, t) / sqrt_one_minus_alphas_cumprob_t)

        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = extract(self.posterior_variance, t, x.shape) 
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise
    
    @torch.no_grad()
    def p_sample_loop(self, shape, save_intermediate_steps=None):
        """
        采样循环，可选择保存中间步骤
        Args:
            shape: 生成图像的形状
            save_intermediate_steps: 要保存的时间步列表，如[1000, 800, 600, 400, 200, 0]
        """
        device = next(self.denoise_model.parameters()).device

        b = shape[0]
        img = torch.randn(shape, device = device)
        imgs = []
        intermediate_imgs = {}  # 保存指定时间步的图像

        if save_intermediate_steps is None:
            save_intermediate_steps = []

        for i in tqdm(reversed(range(0, self.timesteps)), desc = "sampling loop time step", total = self.timesteps):
            # 保存指定时间步的图像
            if i in save_intermediate_steps:
                intermediate_imgs[i] = img.clone().cpu().numpy()
            
            # torch.full((b,), i, device=device, dtype = torch.long)是生成一个长度为batch_size的张量，每个元素都是i（时间步索引）
            img = self.p_sample(img, torch.full((b,), i, device=device, dtype = torch.long), i) 
            
            # 如果是最后一步(i=0)，也保存
            if i == 0 and 0 in save_intermediate_steps:
                intermediate_imgs[0] = img.clone().cpu().numpy()
        
        imgs.append(img.cpu().numpy())
        
        # 如果需要中间步骤，返回字典格式
        if save_intermediate_steps:
            return imgs, intermediate_imgs
        return imgs

    @torch.no_grad()
    def sample(self, image_size, batch_size = 16, channels = 3, save_intermediate_steps=None):
        return self.p_sample_loop(shape=(batch_size, channels, image_size, image_size), 
                                  save_intermediate_steps=save_intermediate_steps)

    def forward(self, mode, **kwargs):
        if mode == "train":
            if "x_start" and "t" in kwargs.keys():
                if "loss_type" and "noise" in kwargs.keys():
                    return self.compute_loss(x_start=kwargs["x_start"], t = kwargs["t"],
                                             noise=kwargs["noise"], loss_type=kwargs["loss_type"])
                elif "loss_type" in kwargs.keys():
                    return self.compute_loss(x_start=kwargs["x_start"], t = kwargs["t"],
                                             loss_type = kwargs["loss_type"])
                elif "noise" in kwargs.keys():
                    return self.compute_loss(x_start=kwargs["x_start"], t=kwargs["t"], noise=kwargs["noise"])
                else:
                    return self.compute_loss(x_start=kwargs["x_start"], t = kwargs["t"])
            else:
                raise ValueError("扩散模型在训练时必须传入参数x_start和t!")
        elif mode == "generate":
            if "image_size" and "batch_size" and "channels" in kwargs.keys():
                return self.sample(image_size=kwargs["image_size"],
                                   batch_size=kwargs["batch_size"],
                                   channels=kwargs["channels"],
                                   save_intermediate_steps=kwargs.get("save_intermediate_steps", None)
                                   )
            else:
                raise ValueError("扩散模型在生成图片时必须传入image_size, batch_size, channels等三个参数！")
        else:
            raise ValueError("mode参数必须从 train 和 generate 两种模式中选择")

