import os
import json
import torch
from models import *
from utils import *
def train_retinex(config, device):
    """训练RetinexNet模型"""
    print("[*] Starting training...")
    
    # 创建目录
    os.makedirs(config['checkpoint_dir'], exist_ok=True)
    os.makedirs(config['sample_dir'], exist_ok=True)
    
    # 初始化模型
    enhancer = LowlightEnhance(device=device)
    
    # 加载数据
    print("[*] Loading training data...")
    train_loader = get_lol_dataloader(
        root_dir=config['data_dir'],
        split='train',
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        patch_size=config['patch_size']
    )
    
    print("[*] Loading evaluation data...")
    eval_loader = get_lol_dataloader(
        root_dir=config['data_dir'],
        split='eval',
        batch_size=1,
        shuffle=False,
        num_workers=config['num_workers']
    )
    
    print(f"[*] Training set size: {len(train_loader.dataset)}")
    print(f"[*] Evaluation set size: {len(eval_loader.dataset)}")
    
    # ===== 阶段1: 训练DecomNet =====
    print("\n[*] Phase 1: Training DecomNet...")
    enhancer.train(
        train_loader=train_loader,
        eval_loader=None,
        epochs=config['epochs'],
        start_lr=config['start_lr'],
        save_dir=os.path.join(config['checkpoint_dir'], 'Decom'),
        sample_dir = config['sample_dir'],
        phase='Decom',
        accumulation_step=config['accumulation_step']
    )
    
    # 加载训练好的DecomNet
    decom_path = os.path.join(config['checkpoint_dir'], 'Decom', f'DecomNet_epoch_{config["epochs"]}.pth')
    if os.path.exists(decom_path):
        enhancer.load_model(decom_path=decom_path)
    
    # ===== 阶段2: 训练RelightNet =====
    print("\n[*] Phase 2: Training RelightNet...")
    enhancer.train(
        train_loader=train_loader,
        eval_loader=eval_loader,
        epochs=config['epochs'],
        start_lr=config['start_lr'],
        save_dir=os.path.join(config['checkpoint_dir'], 'Relight'),
        sample_dir = config['sample_dir'],
        phase='Relight',
        accumulation_step=config['accumulation_step']
    )
    
    print("[*] Training completed!")
