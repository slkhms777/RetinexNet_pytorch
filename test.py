import os
import json
import torch
from models import LowlightEnhance
from utils import *
from train import train_retinex
from test import test_retinex

def test_retinex(config, device):
    """"""
    print("[*] Starting testing...")
    
    if config.get('test_dir') is None:
        print("[!] Please provide 'test_dir' in config.json for testing")
        return
    
    # 创建保存目录
    os.makedirs(config['save_dir'], exist_ok=True)
    
    # 初始化模型
    enhancer = LowlightEnhance(device=device)
    
    # 加载预训练模型
    decom_path = os.path.join(config['checkpoint_dir'], 'Decom', f'DecomNet_epoch_{config["epochs"]}.pth')
    relight_path = os.path.join(config['checkpoint_dir'], 'Relight', f'RelightNet_epoch_{config["epochs"]}.pth')
    
    enhancer.load_model(decom_path=decom_path, relight_path=relight_path)
    
    # 加载测试数据
    print(f"[*] Loading test data from {config['test_dir']}...")
    test_loader = get_lol_dataloader(
        root_dir=config['test_dir'],
        split='eval',
        batch_size=1,
        shuffle=False,
        num_workers=config['num_workers']
    )
    
    # 执行测试
    enhancer.test(
        test_loader=test_loader,
        save_dir=config['save_dir'],
        decom_flag=bool(config['decom'])
    )
    
    print(f"[*] Testing completed! Results saved to {config['save_dir']}")
