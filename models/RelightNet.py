import torch
import torch.nn as nn
import torch.nn.functional as F

class RelightNet(nn.Module):
    def __init__(self, channel=64, kernel_size=3):
        super(RelightNet, self).__init__()
        
        self.conv0 = nn.Conv2d(4, channel, kernel_size, padding=kernel_size // 2)
        
        self.conv1 = nn.Conv2d(channel, channel, kernel_size, stride=2, padding=kernel_size // 2)
        self.conv2 = nn.Conv2d(channel, channel, kernel_size, stride=2, padding=kernel_size // 2)
        self.conv3 = nn.Conv2d(channel, channel, kernel_size, stride=2, padding=kernel_size // 2)
        
        self.deconv1 = nn.Conv2d(channel, channel, kernel_size, padding=kernel_size // 2)
        self.deconv2 = nn.Conv2d(channel, channel, kernel_size, padding=kernel_size // 2)
        self.deconv3 = nn.Conv2d(channel, channel, kernel_size, padding=kernel_size // 2)
        
        self.feature_fusion = nn.Conv2d(channel * 3, channel, 1, padding=0)
        self.output_conv = nn.Conv2d(channel, 1, 3, padding=1)
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x_L, x_R):
        x_cat = torch.cat([x_R, x_L], dim=1)
        
        conv0 = self.conv0(x_cat)
        conv1 = self.relu(self.conv1(conv0))
        conv2 = self.relu(self.conv2(conv1))
        conv3 = self.relu(self.conv3(conv2))
        
        # 上采样和 skip-connection
        up1 = F.interpolate(conv3, size=(conv2.shape[2], conv2.shape[3]), mode='nearest')
        deconv1 = self.relu(self.deconv1(up1)) + conv2
        
        up2 = F.interpolate(deconv1, size=(conv1.shape[2], conv1.shape[3]), mode='nearest')
        deconv2 = self.relu(self.deconv2(up2)) + conv1
        
        up3 = F.interpolate(deconv2, size=(conv0.shape[2], conv0.shape[3]), mode='nearest')
        deconv3 = self.relu(self.deconv3(up3)) + conv0
        
        # 拼接多尺度特征
        deconv1_resize = F.interpolate(deconv1, size=(deconv3.shape[2], deconv3.shape[3]), mode='nearest')
        deconv2_resize = F.interpolate(deconv2, size=(deconv3.shape[2], deconv3.shape[3]), mode='nearest')
        
        feature_gather = torch.cat([deconv1_resize, deconv2_resize, deconv3], dim=1)
        feature_fusion = self.feature_fusion(feature_gather)
        output = self.output_conv(feature_fusion)
        
        return output