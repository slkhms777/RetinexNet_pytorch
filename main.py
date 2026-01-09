import os
import json
import torch
from models import *
from utils import *
from train import train_retinex
from test import test_retinex
import argparse

def main(config_path='config/test_config.json'):
    # 加载配置
    config = load_config(config_path)
    
    # 设置设备
    if config['use_gpu'] and torch.cuda.is_available():
        device = torch.device(f'cuda:{config["gpu_idx"]}')
        print(f"[*] Using GPU: {config['gpu_idx']}")
    else:
        device = torch.device('cpu')
        print("[*] Using CPU")
    
    # 执行训练或测试
    phase = config.get('phase', 'train')
    if phase == 'train':
        train_retinex(config, device)
    elif phase == 'test':
        test_retinex(config, device)
    else:
        raise ValueError("Invalid phase. Choose 'train' or 'test'.")


if __name__ == '__main__':
    argparse = argparse.ArgumentParser()
    argparse.add_argument('--config', type=str, default='config/test_config.json', help='Path to the config file')
    args = argparse.parse_args()
    # config_path = 'config/train_config.json'
    # config_path = 'config/test_config.json'
    config_path = args.config
    main(config_path)