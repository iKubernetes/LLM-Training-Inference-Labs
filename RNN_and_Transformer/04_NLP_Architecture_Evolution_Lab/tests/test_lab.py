import unittest, torch
from src.models import build
from src.datasets import split
from src.metrics import bleu


class TestLab(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        torch.set_num_threads(2)
        self.c = dict(
            width=16, heads=4, layers=1, dropout=0.0, limit=20, ids=list(range(20))
        )

    def test_causal(self):
        x = torch.tensor([[1, 5, 6, 7], [1, 5, 9, 10]])
        for n in ["bigram", "mlp", "rnn", "gru", "lstm", "minigpt_tiny"]:
            z = build(dict(self.c, task="language_modeling", model=n)).eval()(x)
            torch.testing.assert_close(z[0, :2], z[1, :2])

    def test_alignment(self):
        for n in ["bahdanau", "luong_dot", "luong_general"]:
            m = build(dict(self.c, task="translation", model=n)).eval()
            m(torch.tensor([[4, 5, 0], [6, 7, 8]]), torch.tensor([[1, 6], [1, 7]]))
            torch.testing.assert_close(m.weights.sum(-1), torch.ones(2, 2))
            self.assertTrue((m.weights[0, :, 2] == 0).all())

    def test_splits(self):
        for t in ["memory", "classification", "translation", "language_modeling"]:
            c = dict(task=t, file=None, length=8, samples=80)
            s = split(c)
            self.assertEqual(s, split(c))
            self.assertEqual(len({x for rows in s.values() for x, _ in rows}), 80)

    def test_bleu(self):
        self.assertEqual(bleu([("abcd", "abcd")]), 100)
        self.assertEqual(bleu([("", "abcd")]), 0)
