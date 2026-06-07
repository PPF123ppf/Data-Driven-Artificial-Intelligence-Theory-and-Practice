"""第八章：目标检测参考代码。"""

import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


def build_faster_rcnn(num_classes: int):
    """构建Faster R-CNN并替换分类头。

    num_classes包含背景类别。例如，3个前景类别应传入4。
    """
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights="DEFAULT"
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features, num_classes
    )
    return model


def train_one_epoch(model, data_loader, optimizer, device):
    """训练Faster R-CNN一个epoch并返回平均损失。"""
    model.train()
    total_loss = 0.0

    for images, targets in data_loader:
        images = [image.to(device) for image in images]
        targets = [
            {key: value.to(device) for key, value in target.items()}
            for target in targets
        ]

        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / max(len(data_loader), 1)


def build_yolo(weights: str = "yolo11n.pt"):
    """加载Ultralytics YOLO模型。"""
    from ultralytics import YOLO

    return YOLO(weights)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = build_faster_rcnn(num_classes=4).to(device)
    print(f"Faster R-CNN已加载到{device}")

    # YOLO训练和评测示例：
    # yolo = build_yolo("yolo11n.pt")
    # yolo.train(data="data.yaml", epochs=50, imgsz=640)
    # results = yolo.val(data="data.yaml")
    # print(results.box.map50, results.box.map, results.speed)
