from torch import nn


class EnhancedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for i, o in [(3, 32), (32, 64), (64, 128), (128, 256)]:
            layers.extend([nn.Conv2d(i, o, 3, padding=1, bias=False),
                           nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)])
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(0.3), nn.Linear(256, 2))

    def forward(self, x):
        return self.head(self.features(x))
