import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet18_Weights

class DogCatClassifier(nn.Module):
    """
    使用预训练 ResNet18 作为骨干网络，修改最后一层为指定类别数。
    适用于狗猫分类（2类）或 CIFAR-10（10类）。
    """
    def __init__(self, num_classes=2, use_pretrained=True):
        super(DogCatClassifier, self).__init__()
        if use_pretrained:
            # 使用最新的 ImageNet 预训练权重
            self.backbone = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        else:
            self.backbone = models.resnet18(weights=None)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


class SimpleCNN(nn.Module):
    """
    简单 CNN，包含三个卷积块 + 自适应平均池化，可处理任意输入尺寸。
    """
    def __init__(self, num_classes=2, input_size=224):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x