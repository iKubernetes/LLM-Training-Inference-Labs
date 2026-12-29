import json
from pathlib import Path
from common import device_for, load, loader, run_epoch
from dataset import prepare
from predict import parser


if __name__ == '__main__':
    p = parser()
    p.add_argument('--data')
    p.add_argument('--offline', action='store_true')
    p.add_argument('--batch-size', type=int, default=32)
    a = p.parse_args()
    device = device_for(a.device)
    model, ck = load(a.checkpoint, device)
    cfg = ck['config']
    source = cfg.get('source', 'modelscope')
    root, classes, signature = prepare(source, a.data or ck.get('args', {}).get('data'), a.offline)
    if cfg.get('signature', signature) != signature:
        p.error('数据划分与训练时不符，请核对 --data')
    test = loader(root, 'test', ck['config'], a.batch_size, 0)
    loss, acc, matrix = run_epoch(model, test, device)
    result = dict(checkpoint=a.checkpoint, epoch=ck['epoch'], classes=ck['config']['classes'],
                  test_loss=loss, test_accuracy=acc, confusion_matrix=matrix)
    path = Path('outputs')/Path(a.checkpoint).parent.name/'test.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(f'Test loss {loss:.4f} | Accuracy {acc:.2%}', path)
    print('行是真实类别，列是预测类别，顺序为', classes, matrix)
