"""第八章：关键点检测参考代码。"""

import numpy as np
import torch
import torch.nn as nn
import torchvision


class KeypointHeatmapModel(nn.Module):
    """ResNet骨干、转置卷积解码器和热力图预测头。"""

    def __init__(self, num_keypoints: int = 17, backbone: str = "resnet50"):
        super().__init__()
        resnet = getattr(torchvision.models, backbone)(weights="DEFAULT")
        self.encoder = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4,
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(2048, 256, 2, stride=2),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, 2, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(64, num_keypoints, 1)

    def forward(self, inputs):
        features = self.encoder(inputs)
        return self.head(self.decoder(features))


def make_gaussian_heatmaps(
    keypoints,
    image_size,
    output_size,
    sigma: float = 2.0,
):
    """将(x, y, visible)关键点编码为高斯热力图。"""
    image_width, image_height = image_size
    output_width, output_height = output_size
    heatmaps = np.zeros(
        (len(keypoints), output_height, output_width), dtype=np.float32
    )
    grid_x, grid_y = np.meshgrid(
        np.arange(output_width), np.arange(output_height)
    )

    for index, (x_coord, y_coord, visible) in enumerate(keypoints):
        if visible <= 0:
            continue
        heatmap_x = x_coord * output_width / image_width
        heatmap_y = y_coord * output_height / image_height
        squared_distance = (
            (grid_x - heatmap_x) ** 2 + (grid_y - heatmap_y) ** 2
        )
        heatmaps[index] = np.exp(
            -squared_distance / (2 * sigma**2)
        )

    return torch.from_numpy(heatmaps)


def decode_heatmaps(heatmaps, stride: int = 4):
    """使用argmax从热力图解码关键点坐标和置信度。"""
    batch_size, num_keypoints, _, width = heatmaps.shape
    coordinates = torch.zeros(
        batch_size, num_keypoints, 2, device=heatmaps.device
    )
    scores = torch.zeros(
        batch_size, num_keypoints, device=heatmaps.device
    )

    for batch_index in range(batch_size):
        for keypoint_index in range(num_keypoints):
            flat_index = heatmaps[batch_index, keypoint_index].argmax()
            row = torch.div(flat_index, width, rounding_mode="floor")
            column = flat_index % width
            coordinates[batch_index, keypoint_index, 0] = column * stride
            coordinates[batch_index, keypoint_index, 1] = row * stride
            scores[batch_index, keypoint_index] = heatmaps[
                batch_index, keypoint_index, row, column
            ]

    return coordinates, scores


if __name__ == "__main__":
    points = [(80, 60, 1), (120, 100, 1)]
    targets = make_gaussian_heatmaps(
        points, image_size=(256, 192), output_size=(64, 48)
    )
    print("热力图形状：", tuple(targets.shape))
