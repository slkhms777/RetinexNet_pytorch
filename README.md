天津大学2025秋季图像处理实验四：图像增强——RetinexNet的PyTorch实现
Deep Retinex Decomposition for Low-Light Enhancement, BMVC'18


1、环境配置
本项目使用uv管理python环境，使用的依赖在pyproject.toml中定义。
pip install uv
uv sync

2、爬取数据
bash fetch_data.sh

3、训练
python main.py --config config/train_config.json

4、测试
python main.py --config config/test_config.json


