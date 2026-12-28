import argparse
from time import perf_counter
import torch
from PIL import Image
from dataset import transform, rgb
from model import restore, DEVICE


class Predictor:
    def __init__(self):
        self.model = restore()
        self.prepare = transform()

    @torch.inference_mode()
    def __call__(self, image, threshold=0.5):
        if not 0 <= threshold <= 1:
            raise ValueError('阈值应在 0 到 1 之间')
        start = perf_counter()
        x = self.prepare(rgb(image)).unsqueeze(0).to(DEVICE)
        p = self.model(x).sigmoid().item()
        ms = (perf_counter()-start)*1000
        return ('有杯子' if p >= threshold else '无杯子',
                {'有杯子': p, '无杯子': 1-p}, f'{DEVICE} · {ms:.2f} ms')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', required=True)
    parser.add_argument('--threshold', type=float, default=0.5)
    args = parser.parse_args()
    predictor = Predictor()
    with Image.open(args.image) as image:
        label, scores, info = predictor(image, args.threshold)
    print(label, info)
    for name, score in scores.items():
        print(f'{name} {score:.2%}')
