"""离线回归测试：python -m unittest test_data -v"""
import io
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from dataset import inspect
from prepare_hf import convert


class DataTest(unittest.TestCase):
    def test_conflict_and_repeat(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = []
            for i in range(21):
                buf = io.BytesIO()
                Image.new('RGB', (8, 8), (i*10, 0, 0)).save(buf, format='PNG')
                rows.append({'image': {'bytes':buf.getvalue()}, 'labels':i%2})
            rows.append(rows[1])
            rows.append(dict(rows[0], labels=1))
            rows.append({'image':{'bytes':b'broken'},'labels':1})
            file = root/'sample.parquet'
            pq.write_table(pa.Table.from_pylist(rows), file)
            report = convert([file], root, len(rows))
            self.assertEqual(len(report['skipped']), 4)
            self.assertEqual(inspect(root, True)[0], ['cats','dogs'])
            self.assertEqual(len({p.name for p in root.glob('*/*/*.png')}), 20)
            (root/'val'/'dogs'/'bad.jpg').touch()
            with self.assertRaises(ValueError):
                inspect(root)


if __name__ == '__main__':
    unittest.main()
