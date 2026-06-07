"""第八章：单目深度估计参考代码。"""

import torch
import torch.nn as nn
import torchvision


class DepthEstimator(nn.Module):
    """ResNet编码器和逐步上采样解码器。"""

    def __init__(self, backbone: str = "resnet50"):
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
            self._up_block(2048, 512),
            self._up_block(512, 256),
            self._up_block(256, 128),
            self._up_block(128, 64),
            self._up_block(64, 32),
        )
        self.depth_head = nn.Sequential(
            nn.Conv2d(32, 1, 3, padding=1),
            nn.Softplus(),
        )

    @staticmethod
    def _up_block(in_channels: int, out_channels: int):
        return nn.Sequential(
            nn.ConvTranspose2d(
                in_channels, out_channels, 2, stride=2
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, inputs):
        features = self.encoder(inputs)
        return self.depth_head(self.decoder(features))


def masked_l1_loss(predicted_depth, target_depth, valid_mask):
    """只在有效深度像素上计算L1损失。"""
    valid_count = valid_mask.sum()
    if valid_count.item() == 0:
        return predicted_depth.sum() * 0.0
    return torch.abs(
        predicted_depth[valid_mask] - target_depth[valid_mask]
    ).mean()


def compute_depth_metrics(predicted_depth, target_depth, valid_mask):
    """计算AbsRel、RMSE和delta1。"""
    predicted = predicted_depth[valid_mask].clamp(min=1e-3)
    target = target_depth[valid_mask].clamp(min=1e-3)
    if predicted.numel() == 0:
        return {"AbsRel": float("nan"), "RMSE": float("nan"), "delta1": 0.0}

    abs_rel = torch.mean(torch.abs(predicted - target) / target).item()
    rmse = torch.sqrt(torch.mean((predicted - target) ** 2)).item()
    ratio = torch.maximum(predicted / target, target / predicted)
    delta_1 = torch.mean((ratio < 1.25).float()).item()
    return {"AbsRel": abs_rel, "RMSE": rmse, "delta1": delta_1}


def train_step(
    model,
    images,
    depths,
    valid_masks,
    optimizer,
    device,
) -> float:
    model.train()
    images = images.to(device)
    depths = depths.to(device)
    valid_masks = valid_masks.to(device).bool()

    predicted_depth = model(images)
    loss = masked_l1_loss(predicted_depth, depths, valid_masks)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


if __name__ == "__main__":
    network = DepthEstimator()
    sample = torch.randn(1, 3, 224, 224)
    output = network(sample)
    print("深度图形状：", tuple(output.shape))
