from torch import nn
from torchvision.models import resnet18, ResNet18_Weights


def build_resnet(pretrained=False, freeze=False):
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    if freeze:
        model.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model
