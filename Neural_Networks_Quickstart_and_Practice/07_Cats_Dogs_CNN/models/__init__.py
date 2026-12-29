from .minimal_cnn import MinimalCNN
from .enhanced_cnn import EnhancedCNN
from .resnet18 import build_resnet

RESNETS = ('resnet18-scratch', 'resnet18', 'resnet18-finetune')
EXPERIMENTS = ('minimal', 'augmented', 'enhanced') + RESNETS


def build(name, pretrained=False, freeze=False):
    if name in RESNETS:
        return build_resnet(pretrained, freeze)
    if name == 'enhanced':
        return EnhancedCNN()
    if name in ('minimal', 'augmented'):
        return MinimalCNN()
    raise ValueError(name)
