from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'outputs'
CK = ROOT / 'checkpoints'
CLASSES = ['0_no_cup', '1_cup']
SIZE, BATCH, EPOCHS, LR, SEED = 128, 32, 30, 0.001, 42
EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
