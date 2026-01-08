import torch
import torch.nn as nn

class DecomNet(nn.Module):
    def __init__(self, layer_num=5, channel=64, kernel_size=3):
        super(DecomNet, self).__init__()
        self.layer_num = layer_num
        
        # 粗特征提取
        self.shallow_feature = nn.Conv2d(4, channel, kernel_size * 3, padding=(kernel_size * 3) // 2)
        # 卷积 + 激活
        self.activated_layers = nn.ModuleList([
            nn.Conv2d(channel, channel, kernel_size, padding=kernel_size // 2)
            for _ in range(layer_num)
        ])
        # 重建层
        self.recon_layer = nn.Conv2d(channel, 4, kernel_size, padding=kernel_size // 2)
        
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # 提取值最大的通道
        x_max = torch.max(x, dim=1, keepdim=True)[0]
        x_cat = torch.cat([x_max, x], dim=1) # 在channel维度cat，ch=4
        
        # 粗特征提取
        h = self.shallow_feature(x_cat)
        
        # 卷积 + 激活
        for layer in self.activated_layers:
            h = self.relu(layer(h))
        
        # 重建
        h = self.recon_layer(h)
        
        R = self.sigmoid(h[:, 0:3, :, :])
        L = self.sigmoid(h[:, 3:4, :, :])
        
        return R, L
    
if __name__ == "__main__":
    model = DecomNet()
    input_tensor = torch.randn(8, 3, 400, 600)  # Example input
    R, L = model(input_tensor)
    print("R shape:", R.shape)
    print("L shape:", L.shape)