import shutil
from datetime import datetime
from pathlib import Path
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from config import OUT, CLASSES
from dataset import loader
from model import restore, DEVICE
from scripts.check_dataset import check


@torch.inference_mode()
def main():
    check()
    model = restore()
    test = loader('test')
    actual, predicted = [], []
    for x, y in test:
        actual.extend(y.tolist())
        predicted.extend((model(x.to(DEVICE)) >= 0).long().tolist())
    report = classification_report(actual, predicted, target_names=CLASSES,
                                   digits=4, zero_division=0)
    print(report)
    dest = OUT/'misclassified'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    dest.mkdir(parents=True)
    for i, (a, b) in enumerate(zip(actual, predicted)):
        if a != b:
            src = Path(test.dataset.samples[i][0])
            shutil.copy2(src, dest/f'{i}_true{a}_pred{b}{src.suffix}')
    (OUT/'classification_report.txt').write_text(report, encoding='utf8')
    ConfusionMatrixDisplay.from_predictions(actual, predicted, display_labels=CLASSES)
    plt.savefig(OUT/'confusion_matrix.png', bbox_inches='tight')


if __name__ == '__main__':
    main()
