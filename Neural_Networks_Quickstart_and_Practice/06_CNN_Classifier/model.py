import torch
from torch import nn
from config import CK, SIZE, CLASSES


class CupCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(*[
            nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
            for a, b in [(3, 16), (16, 32), (32, 64)]
        ])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def restore():
    path = CK / 'best_model.pth'
    if not path.exists():
        raise SystemExit('缺少最佳模型，请先运行 python train.py')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['size'] != SIZE or state['classes'] != CLASSES:
        raise ValueError('权重与当前输入尺寸或类别不匹配')
    model = CupCNN()
    model.load_state_dict(state['weights'])
    return model.to(DEVICE).eval()
