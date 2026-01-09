import json
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
import random

def data_augmentation(image, mode):
    """8种数据增强模式"""
    if mode == 0:
        return image.copy()
    elif mode == 1:
        return np.flipud(image).copy()
    elif mode == 2:
        return np.rot90(image).copy()
    elif mode == 3:
        image = np.rot90(image)
        return np.flipud(image).copy()
    elif mode == 4:
        return np.rot90(image, k=2).copy()
    elif mode == 5:
        image = np.rot90(image, k=2)
        return np.flipud(image).copy()
    elif mode == 6:
        return np.rot90(image, k=3).copy()
    elif mode == 7:
        image = np.rot90(image, k=3)
        return np.flipud(image).copy()


class LOLDataset(Dataset):
    def __init__(self, root_dir, split="train", patch_size=None, transform=None):
        """
        root_dir: 数据集根目录
        split: "train" 或 "eval"
        patch_size: 训练时的patch大小（仅在split='train'时使用）
        transform: 可选的图像变换
        """
        if split == "train":
            base_dir = os.path.join(root_dir, "our485")
        elif split == "eval":
            base_dir = os.path.join(root_dir, "eval15")
        else:
            raise ValueError("split 必须为 'train' 或 'eval'")

        self.low_dir = os.path.join(base_dir, 'low')
        self.high_dir = os.path.join(base_dir, 'high')
        self.split = split
        self.patch_size = patch_size
        self.transform = transform

        valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
        self.low_images = sorted([f for f in os.listdir(self.low_dir) if f.lower().endswith(valid_extensions)])
        self.high_images = sorted([f for f in os.listdir(self.high_dir) if f.lower().endswith(valid_extensions)])

    def __len__(self):
        if self.split == 'train' and self.patch_size:
            return len(self.low_images) * 10
        return len(self.low_images)

    def __getitem__(self, idx):
        if self.split == 'train' and self.patch_size:
            image_idx = idx % len(self.low_images)
            low_path = os.path.join(self.low_dir, self.low_images[image_idx])
            high_path = os.path.join(self.high_dir, self.high_images[image_idx])

            low_img = np.array(Image.open(low_path).convert('RGB'), dtype=np.float32) / 255.0
            high_img = np.array(Image.open(high_path).convert('RGB'), dtype=np.float32) / 255.0

            h, w, _ = low_img.shape
            x = random.randint(0, max(0, h - self.patch_size))
            y = random.randint(0, max(0, w - self.patch_size))

            low_patch = low_img[x:x+self.patch_size, y:y+self.patch_size, :]
            high_patch = high_img[x:x+self.patch_size, y:y+self.patch_size, :]

            rand_mode = random.randint(0, 7)
            low_patch = data_augmentation(low_patch, rand_mode)
            high_patch = data_augmentation(high_patch, rand_mode)

            low_patch = torch.from_numpy(low_patch).permute(2, 0, 1).float()
            high_patch = torch.from_numpy(high_patch).permute(2, 0, 1).float()
        else:
            low_path = os.path.join(self.low_dir, self.low_images[idx])
            high_path = os.path.join(self.high_dir, self.high_images[idx])

            low_img = np.array(Image.open(low_path).convert('RGB'), dtype=np.float32) / 255.0
            high_img = np.array(Image.open(high_path).convert('RGB'), dtype=np.float32) / 255.0

            low_patch = torch.from_numpy(low_img).permute(2, 0, 1).float()
            high_patch = torch.from_numpy(high_img).permute(2, 0, 1).float()

        return {'low': low_patch, 'high': high_patch}


def get_lol_dataloader(root_dir="lol_dataset", split="train", batch_size=8, shuffle=True, 
                       num_workers=4, transform=None, patch_size=None):
    """获取LOL数据集DataLoader"""
    if not os.path.exists(root_dir):
        raise RuntimeError(f"未找到数据集目录: {root_dir}，请先下载并解压。")

    dataset = LOLDataset(root_dir, split=split, patch_size=patch_size, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, drop_last=True, pin_memory=True)

def load_config(config_path='config.json'):
    """加载配置文件"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    return config

if __name__ == '__main__':
    config_path = 'config/train_config.json'
    # 加载配置
    config = load_config(config_path)
    
    dataloader = get_lol_dataloader(config['data_dir'], patch_size=config['patch_size'])
    sum = 0
    for data in dataloader:
        print(data['low'].shape, data['high'].shape)
        sum += data['low'].shape[0]
    print(sum) #4848