import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from download import fetch


class DownloadTest(unittest.TestCase):
    def test_download_and_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root/'data'/'train.zip'
            target.parent.mkdir()
            payload = b'test download'
            (root/target.name).write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            fetch(target, False, root.as_uri()+'/', digest)
            self.assertEqual(target.read_bytes(), payload)
            fetch(target, True, '', digest)
            with patch('download.time.sleep'), self.assertRaises(ValueError):
                fetch(target, False, root.as_uri()+'/', 'wrong')
            self.assertEqual(list(target.parent.iterdir()), [target])
            self.assertEqual(target.read_bytes(), payload)


class ProgressTest(unittest.TestCase):
    def test_progress(self):
        import io
        from contextlib import redirect_stdout
        from download import transfer
        for tty in (False, True):
            for known in (False, True):
                payload = b'x' * 1048576
                response = io.BytesIO(payload)
                response.headers = {'Content-Length':str(len(payload))} if known else {}
                log = io.StringIO()
                log.isatty = lambda: tty
                with redirect_stdout(log):
                    digest = transfer(response, io.BytesIO(), 'sample.zip')
                self.assertEqual(digest, hashlib.sha256(payload).hexdigest())
                self.assertEqual('100.0%' in log.getvalue(), known)
                self.assertEqual('预计剩余' in log.getvalue(), known)
                self.assertEqual('\r' in log.getvalue(), tty)
                self.assertIn('/s', log.getvalue())
