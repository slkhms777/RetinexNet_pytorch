import json
import os
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms

class LOLDataset(Dataset):
    def __init__(self, root_dir, split="train", transform=None):
        """
        root_dir: 数据集根目录
        split: "train" 或 "eval"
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
        
        IMG_EXTENSIONS = {'.png', '.jpg', '.jpeg'}
        
        self.low_images = sorted(
            f for f in os.listdir(self.low_dir)
            if os.path.splitext(f)[1].lower() in IMG_EXTENSIONS
        )
        self.high_images = sorted(
            f for f in os.listdir(self.high_dir)
            if os.path.splitext(f)[1].lower() in IMG_EXTENSIONS
        )

        # 可选：添加一致性检查（推荐）
        assert len(self.low_images) == len(self.high_images), \
            f"低光图像数量 ({len(self.low_images)}) 与高光图像数量 ({len(self.high_images)}) 不匹配！"
        assert self.low_images == self.high_images, \
            "低光和高光文件名不一致，请检查数据集结构！"

        self.transform = transform

    def __len__(self):
        return len(self.low_images)

    def __getitem__(self, idx):
        low_path = os.path.join(self.low_dir, self.low_images[idx])
        high_path = os.path.join(self.high_dir, self.high_images[idx])
        low_img = Image.open(low_path).convert('RGB')
        high_img = Image.open(high_path).convert('RGB')
        if self.transform:
            low_img = self.transform(low_img)
            high_img = self.transform(high_img)
        return {'low': low_img, 'high': high_img}

def get_lol_dataloader(root_dir="dataset/lol_dataset", split="train", batch_size=8, shuffle=True, num_workers=4, transform=None):
    if not os.path.exists(root_dir):
        raise RuntimeError("请先下载lol-dataset数据集并解压到指定目录。")
    
    if transform is None:
        transform = transforms.Compose([
            transforms.ToTensor(),
            # 水平翻转增强（仅训练集）
            transforms.RandomHorizontalFlip() if split == "train" else transforms.Lambda(lambda x: x)
        ])

    dataset = LOLDataset(root_dir, split=split, transform=transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=True
    )

def load_config(config_path='config.json'):
    """加载配置文件"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    return config