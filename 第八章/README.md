# 第八章：计算机视觉应用与实践

本目录包含第八章四类基础视觉任务的教学参考代码。

## 文件说明

- `object_detection.py`：Faster R-CNN训练骨架与YOLO加载示例。
- `semantic_segmentation.py`：U-Net、单步训练和mIoU计算。
- `keypoint_detection.py`：关键点热力图模型、编码与解码工具。
- `depth_estimation.py`：单目深度估计模型、损失与评测指标。
- `requirements.txt`：示例代码所需的主要Python依赖。

## 环境安装

```bash
python -m venv .venv
pip install -r requirements.txt
```

PyTorch和TorchVision应根据本机CUDA版本安装。具体安装命令以PyTorch官方网站为准。

## 使用说明

这些文件提供模型结构和核心训练步骤，不包含具体数据集读取代码。使用时需要根据任务准备相应的`Dataset`和`DataLoader`，并调整类别数、关键点数量、数据路径与训练参数。
