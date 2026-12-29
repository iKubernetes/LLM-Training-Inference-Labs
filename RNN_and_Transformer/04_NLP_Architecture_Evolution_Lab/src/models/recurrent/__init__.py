from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def cell(name):
    return nn.LSTM if "lstm" in name else nn.GRU if "gru" in name else nn.RNN


def run(net, x, mask):
    packed = pack_padded_sequence(
        x, (~mask).sum(1).cpu(), batch_first=True, enforce_sorted=False
    )
    out, state = net(packed)
    return pad_packed_sequence(out, batch_first=True)[0], state
