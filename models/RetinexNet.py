import torch
import torch.nn as nn
import torch.optim as optim
import os
import time
import numpy as np
from tqdm import tqdm
from .DecomNet import DecomNet
from .RelightNet import RelightNet

class RetinexNet(nn.Module):
    def __init__(self):
        super(RetinexNet, self).__init__()
        self.DecomNet = DecomNet(layer_num=5, channel=64, kernel_size=3)
        self.RelightNet = RelightNet(channel=64, kernel_size=3)
    
    def forward(self, x_low, x_high=None):
        # 分解
        R_low, I_low = self.DecomNet(x_low)
        
        if x_high is not None:
            R_high, I_high = self.DecomNet(x_high)
        else:
            R_high, I_high = None, None
        
        # 增强
        I_delta = self.RelightNet(I_low, R_low)
        
        return R_low, I_low, R_high, I_high, I_delta
    
    def gradient(self, input_tensor, direction):
        self.smooth_kernel_x = torch.FloatTensor([[0, 0], [-1, 1]]).reshape(1, 1, 2, 2).to(input_tensor.device)
        self.smooth_kernel_y = torch.FloatTensor([[0, -1], [0, 1]]).reshape(1, 1, 2, 2).to(input_tensor.device)
        
        if direction == "x":
            kernel = self.smooth_kernel_x
        elif direction == "y":
            kernel = self.smooth_kernel_y
        
        channels = input_tensor.shape[1]
        kernel = kernel.repeat(channels, 1, 1, 1)

        input_padded = nn.functional.pad(input_tensor, (0, 1, 0, 1), mode='constant', value=0)
        
        grad = torch.abs(nn.functional.conv2d(input_padded, kernel, groups=channels))
        return grad
    
    def ave_gradient(self, input_tensor, direction):
        grad = self.gradient(input_tensor, direction)
        # kernel=3, stride=1, padding=1 在PyTorch中保持尺寸H*W，与TF SAME(k=3,s=1)一致
        return nn.functional.avg_pool2d(grad, kernel_size=3, stride=1, padding=1)
    
    def smooth(self, x_I, x_R):
        # Convert R to grayscale
        input_R_gray = 0.299 * x_R[:, 0:1, :, :] + 0.587 * x_R[:, 1:2, :, :] + 0.114 * x_R[:, 2:3, :, :]
        
        grad_x = self.gradient(x_I, 'x') * torch.exp(-10 * self.ave_gradient(input_R_gray, 'x'))
        grad_y = self.gradient(x_I, 'y') * torch.exp(-10 * self.ave_gradient(input_R_gray, 'y'))
        
        return torch.mean(grad_x + grad_y)


class LowlightEnhance:
    def __init__(self, device='cuda'):
        self.device = device
        self.model = RetinexNet().to(device)
        self.DecomNet_layer_num = 5
    
    def get_loss_decom(self, x_low, x_high, R_low, I_low, R_high, I_high):
        """分解损失"""
        # 重建损失
        recon_loss_low = torch.mean(torch.abs(R_low * I_low - x_low))
        recon_loss_high = torch.mean(torch.abs(R_high * I_high - x_high))
        # 互重建损失
        recon_loss_mutal_low = torch.mean(torch.abs(R_high * I_low - x_low))
        recon_loss_mutal_high = torch.mean(torch.abs(R_low * I_high - x_high))
        
        # 反射率一致性损失
        equal_R_loss = torch.mean(torch.abs(R_low - R_high))
        
        # 光滑损失
        Ismooth_loss_low = self.model.smooth(I_low, R_low)
        Ismooth_loss_high = self.model.smooth(I_high, R_high)
        
        # 分解损失总和
        loss_Decom = (recon_loss_low + recon_loss_high + 
                      0.001 * recon_loss_mutal_low + 0.001 * recon_loss_mutal_high + 
                      0.1 * Ismooth_loss_low + 0.1 * Ismooth_loss_high + 
                      0.01 * equal_R_loss)
        
        return loss_Decom
    
    def get_loss_relight(self, x_low, x_high, R_low, I_delta):
        """增强损失"""
        # 增强损失
        relight_loss = torch.mean(torch.abs(R_low * I_delta - x_high))
        
        # 光滑损失
        Ismooth_loss_delta = self.model.smooth(I_delta, R_low)
        
        loss_Relight = relight_loss + 3 * Ismooth_loss_delta
        
        return loss_Relight
    
    def train(self, train_loader, eval_loader, epochs, start_lr, save_dir, sample_dir, phase='Decom', accumulation_step=1, eval_every_epoch=10):
        """
        phase: 'Decom' or 'Relight'
        accumulation_step: 梯度累积步数
        """
        if phase == 'Decom':
            # 解冻 DecomNet, 冻结 RelightNet
            for param in self.model.DecomNet.parameters():
                param.requires_grad = True
            for param in self.model.RelightNet.parameters():
                param.requires_grad = False
            
            optimizer = optim.Adam(self.model.DecomNet.parameters(), lr=start_lr)
        else:
            # 解冻 RelightNet, 冻结 DecomNet
            for param in self.model.RelightNet.parameters():
                param.requires_grad = True
            for param in self.model.DecomNet.parameters():
                param.requires_grad = False
                
            optimizer = optim.Adam(self.model.RelightNet.parameters(), lr=start_lr)
        
        # 学习率调度：前20个epoch用初始lr，之后降为1/10
        def get_lr(epoch, start_lr):
            if epoch < 20:
                return start_lr
            else:
                return start_lr / 10.0
        
        self.model.train()
        
        for epoch in range(epochs):
            current_lr = get_lr(epoch, start_lr)
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr
            
            epoch_loss = 0
            start_time = time.time()
            with tqdm(train_loader, dynamic_ncols=True) as tqdmTrainLoader:
                for batch_idx, batch in enumerate(tqdmTrainLoader):
                    x_low = batch['low'].to(self.device)
                    x_high = batch['high'].to(self.device)
                    
                    if phase == 'Decom':
                        R_low, I_low, R_high, I_high, I_delta = self.model(x_low, x_high)
                        loss = self.get_loss_decom(x_low, x_high, R_low, I_low, R_high, I_high)
                    else:
                        # 训练 RelightNet 时，DecomNet 输出需要 detach()
                        with torch.no_grad():
                            R_low, I_low, _, _, _ = self.model(x_low, None)
                        R_low = R_low.detach()
                        I_low = I_low.detach()
                        I_delta = self.model.RelightNet(I_low, R_low)
                        loss = self.get_loss_relight(x_low, x_high, R_low, I_delta)
                    
                    # 梯度累积
                    loss = loss / accumulation_step
                    loss.backward()
                    
                    # 累积步数后更新
                    if (batch_idx + 1) % accumulation_step == 0:
                        optimizer.step()
                        optimizer.zero_grad()
                    
                    epoch_loss += loss.item() * accumulation_step
                    tqdmTrainLoader.set_postfix({
                        'epoch': f'{epoch+1}/{epochs}',
                        'loss': f'{loss.item() * accumulation_step:.6f}', 
                        'lr': f'{current_lr:.6f}'
                    })
                
            avg_loss = epoch_loss / len(train_loader)
            print(f'phase {phase}, Epoch {epoch+1} Average Loss: {avg_loss:.6f}')
            
            # Save checkpoint
            if (epoch + 1) % eval_every_epoch == 0:
                self.save_model(save_dir, phase, epoch + 1)
                if eval_loader is not None and phase == 'Relight':
                    self.test(eval_loader, os.path.join(sample_dir, f'epoch_{epoch+1}_eval_results'), decom_flag=False)
    
    def save_model(self, save_dir, phase, epoch):
        os.makedirs(save_dir, exist_ok=True)
        if phase == 'Decom':
            path = os.path.join(save_dir, f'DecomNet_epoch_{epoch}.pth')
            torch.save(self.model.DecomNet.state_dict(), path)
        else:
            path = os.path.join(save_dir, f'RelightNet_epoch_{epoch}.pth')
            torch.save(self.model.RelightNet.state_dict(), path)
        print(f'[*] Model saved to {path}')
    
    def load_model(self, decom_path=None, relight_path=None):
        if decom_path and os.path.exists(decom_path):
            self.model.DecomNet.load_state_dict(torch.load(decom_path, map_location=self.device))
            print(f'[*] DecomNet loaded from {decom_path}')
        
        if relight_path and os.path.exists(relight_path):
            self.model.RelightNet.load_state_dict(torch.load(relight_path, map_location=self.device))
            print(f'[*] RelightNet loaded from {relight_path}')
    
    def test(self, test_loader, sample_dir, decom_flag=False):
        self.model.eval()
        os.makedirs(sample_dir, exist_ok=True)
        
        with torch.no_grad():
            for idx, batch in enumerate(test_loader):
                input_low = batch['low'].to(self.device)
                
                R_low, I_low, _, _, I_delta = self.model(input_low)
                
                S = R_low * I_delta
                
                # Save results
                if decom_flag:
                    self.save_image(R_low, os.path.join(sample_dir, f'{idx}_R_low.png'))
                    self.save_image(I_low, os.path.join(sample_dir, f'{idx}_I_low.png'))
                    self.save_image(I_delta, os.path.join(sample_dir, f'{idx}_I_delta.png'))
                
                self.save_image(S, os.path.join(sample_dir, f'{idx}_enhanced.png'))
                
                print(f'Processed image {idx+1}/{len(test_loader)}')
    
    def save_image(self, img_tensor, path):
        from torchvision.utils import save_image
        save_image(img_tensor, path)