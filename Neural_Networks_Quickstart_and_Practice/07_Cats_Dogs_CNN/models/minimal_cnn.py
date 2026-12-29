from torch import nn


class MinimalCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for i, o in [(3, 16), (16, 32), (32, 64)]:
            layers.extend([nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)])
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 2))

    def forward(self, x):
        return self.head(self.features(x))
