import argparse
from PIL import Image, ImageOps
import torch
from common import load, transform, device_for


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='checkpoints/minimal/best.pth')
    p.add_argument('--device', default='auto')
    return p


class Predictor:
    def __init__(self, args):
        self.device = device_for(args.device)
        self.model, self.ck = load(args.checkpoint, self.device)
        self.cfg = self.ck['config']
        self.transform = transform(self.cfg)

    @torch.inference_mode()
    def __call__(self, image):
        image = ImageOps.exif_transpose(image).convert('RGB')
        x = self.transform(image).unsqueeze(0).to(self.device)
        scores = self.model(x).softmax(1)[0].tolist()
        return dict(zip(self.cfg['classes'], scores))


if __name__ == '__main__':
    p = parser()
    p.add_argument('images', nargs='*', help='省略图片时进入交互模式')
    args = p.parse_args()
    predict = Predictor(args)

    def show(path):
        with Image.open(path) as image:
            scores = predict(image)
        print(path, '=>', max(scores, key=scores.get),
              ' '.join(f'{k}={v:.4%}' for k, v in scores.items()))

    for path in args.images:
        show(path)
    while not args.images:
        try:
            path = input('输入图片路径，q 退出 > ').strip()
            if path.lower() in ('q', 'quit', 'exit'):
                break
            if path:
                show(path)
        except (OSError, ValueError) as e:
            print(e)
        except (EOFError, KeyboardInterrupt):
            break
