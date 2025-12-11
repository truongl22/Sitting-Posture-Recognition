import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet18_Weights, MobileNet_V2_Weights


class PostureClassifier(nn.Module):

    def __init__(self, num_classes: int = 2, model_name: str = 'resnet18', pretrained: bool = True,
                 freeze_backbone: bool = False):
        super(PostureClassifier, self).__init__()

        self.model_name = model_name
        self.num_classes = num_classes

        if model_name == 'resnet18':
            if pretrained:
                self.backbone = models.resnet18(weights=ResNet18_Weights.DEFAULT)
            else:
                self.backbone = models.resnet18(weights=None)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Linear(num_features, num_classes)

        elif model_name == 'mobilenet_v2':
            if pretrained:
                self.backbone = models.mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
            else:
                self.backbone = models.mobilenet_v2(weights=None)
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(num_features, num_classes))
        else:
            raise ValueError(f"Unsupported model: {model_name}. Choose 'resnet18' or 'mobilenet_v2'")

        if freeze_backbone:
            if model_name == 'resnet18':
                for param in list(self.backbone.parameters())[:-2]:
                    param.requires_grad = False
            elif model_name == 'mobilenet_v2':
                for param in list(self.backbone.parameters())[:-2]:
                    param.requires_grad = False

    def forward(self, x):
        return self.backbone(x)

    def get_model_info(self):
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            'model_name': self.model_name,
            'num_classes': self.num_classes,
            'total_params': total_params,
            'trainable_params': trainable_params
        }


def create_model(num_classes: int = 2, model_name: str = 'resnet18', pretrained: bool = True,
                 freeze_backbone: bool = False, device: str = 'cpu') -> PostureClassifier:
    model = PostureClassifier(
        num_classes=num_classes,
        model_name=model_name,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone
    )
    model = model.to(device)
    return model
