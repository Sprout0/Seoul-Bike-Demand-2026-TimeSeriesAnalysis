"""딥러닝 모델. 기본 환경(base)의 PyTorch를 CPU로 사용한다.

python src/run_deep.py select / test
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import math
from itertools import product

import numpy as np
import torch
from torch import nn

from common import H, run_models, stage_from_args, weekday_dummies

L, N_SEEDS = 28, 5  # 입력 길이(일), 초깃값을 바꿔 학습하는 횟수
N_PAST, N_FUT = 9, 8  # 이용량 + 요일 7 + 공휴일 / 요일 7 + 공휴일


class Head(nn.Module):
    """과거를 요약한 값과 예측할 7일의 달력 정보로 7일을 한 번에 예측한다."""

    def __init__(self, size, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(size + H * N_FUT, hidden), nn.ReLU(), nn.Linear(hidden, H))

    def forward(self, z, fut):
        return self.net(torch.cat([z, fut.flatten(1)], 1))


class FFN(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(L * N_PAST, hidden), nn.ReLU())
        self.head = Head(hidden, hidden)

    def forward(self, past, fut):
        return self.head(self.enc(past.flatten(1)), fut)


class Recurrent(nn.Module):
    def __init__(self, hidden, cell, layers=1, bidirectional=False):
        super().__init__()
        self.rnn = cell(N_PAST, hidden, layers, batch_first=True, bidirectional=bidirectional)
        self.n_dir = 2 if bidirectional else 1
        self.head = Head(hidden * self.n_dir, hidden)

    def forward(self, past, fut):
        _, state = self.rnn(past)
        state = state[0] if isinstance(state, tuple) else state
        return self.head(torch.cat(list(state[-self.n_dir:]), 1), fut)


class CNN(nn.Module):
    """간격을 1, 2, 4로 늘린 1D 합성곱. 미래 시점을 보지 않도록 왼쪽에만 0을 채운다."""

    def __init__(self, hidden):
        super().__init__()
        self.layers = nn.ModuleList()
        size = N_PAST
        for dilation in (1, 2, 4):
            self.layers.append(nn.Conv1d(size, hidden, 3, dilation=dilation))
            size = hidden
        self.head = Head(hidden, hidden)

    def forward(self, past, fut):
        z = past.transpose(1, 2)
        for conv in self.layers:
            z = torch.relu(conv(nn.functional.pad(z, (2 * conv.dilation[0], 0))))
        return self.head(z[:, :, -1], fut)


class Seq2Seq(nn.Module):
    """GRU 인코더-디코더. 디코더는 앞에서 예측한 값과 그날의 달력 정보를 받아 하루씩 예측한다."""

    def __init__(self, hidden, attention=False):
        super().__init__()
        self.enc = nn.GRU(N_PAST, hidden, batch_first=True)
        self.dec = nn.GRUCell(1 + N_FUT, hidden)
        self.attention, self.scale = attention, math.sqrt(hidden)
        self.out = nn.Linear(hidden * (2 if attention else 1), 1)

    def forward(self, past, fut):
        memory, state = self.enc(past)
        s, prev, outs = state[-1], past[:, -1, :1], []
        for k in range(H):
            s = self.dec(torch.cat([prev, fut[:, k]], 1), s)
            z = s
            if self.attention:  # 스케일드 닷 프로덕트 어텐션
                a = torch.softmax((memory @ s.unsqueeze(2)).squeeze(2) / self.scale, 1)
                z = torch.cat([s, (a.unsqueeze(1) @ memory).squeeze(1)], 1)
            prev = self.out(z)
            outs.append(prev)
        return torch.cat(outs, 1)


class Transformer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.past_in, self.fut_in = nn.Linear(N_PAST, hidden), nn.Linear(N_FUT, hidden)
        self.net = nn.Transformer(hidden, 4, 1, 1, hidden * 2, dropout=0.1, batch_first=True)
        self.out = nn.Linear(hidden, 1)
        pos = torch.arange(L + H).unsqueeze(1)
        div = torch.exp(torch.arange(0, hidden, 2) * (-math.log(10000.0) / hidden))
        pe = torch.zeros(L + H, hidden)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)
        self.register_buffer("mask", torch.triu(torch.ones(H, H, dtype=torch.bool), 1))

    def forward(self, past, fut):
        src = self.past_in(past) + self.pe[:L]
        tgt = self.fut_in(fut) + self.pe[L:]
        return self.out(self.net(src, tgt, tgt_mask=self.mask)).squeeze(2)


ARCH = {
    "ffn": FFN,
    "rnn": lambda h: Recurrent(h, nn.RNN),
    "stacked_rnn": lambda h: Recurrent(h, nn.RNN, layers=2),
    "bi_rnn": lambda h: Recurrent(h, nn.RNN, bidirectional=True),
    "lstm": lambda h: Recurrent(h, nn.LSTM),
    "gru": lambda h: Recurrent(h, nn.GRU),
    "cnn": CNN,
    "seq2seq": Seq2Seq,
    "seq2seq_attention": lambda h: Seq2Seq(h, attention=True),
    "transformer": Transformer,
}


def windows(hist, future):
    y = hist["y"].to_numpy()
    n, scale = len(y), y.std()
    idx = hist.index.append(future.index)
    cal = np.column_stack([weekday_dummies(idx, drop_first=False),
                           np.concatenate([hist["holiday"].to_numpy(), future["holiday"].to_numpy()])])

    def item(i):
        level = y[i - 7: i].mean()
        past = np.column_stack([(y[i - L: i] - level) / scale, cal[i - L: i]])
        return past, cal[i: i + H], level

    train = [(*item(i), y[i: i + H]) for i in range(L, n - H + 1)]  # 7일이 모두 예측 시작 전인 표본만 학습한다
    past = np.stack([a[0] for a in train])
    fut = np.stack([a[1] for a in train])
    target = np.stack([(a[3] - a[2]) / scale for a in train])
    p_new, f_new, level = item(n)
    to = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)  # noqa: E731
    return to(past), to(fut), to(target), to(p_new[None]), to(f_new[None]), level, scale


def deep_model(hist, future, arch, hidden, epochs):
    torch.set_num_threads(1)
    past, fut, target, p_new, f_new, level, scale = windows(hist, future)
    preds = []
    for seed in range(N_SEEDS):
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        net = ARCH[arch](hidden)
        opt = torch.optim.Adam(net.parameters(), lr=0.003, weight_decay=1e-3)
        net.train()
        for _ in range(epochs):
            for b in torch.randperm(len(past), generator=gen).split(64):
                opt.zero_grad()
                loss = nn.functional.mse_loss(net(past[b], fut[b]), target[b])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
        net.eval()
        with torch.no_grad():
            preds.append(net(p_new, f_new)[0].numpy() * scale + level)
    return np.mean(preds, axis=0)


LABELS = {"ffn": "FFN", "rnn": "RNN", "stacked_rnn": "적층 RNN", "bi_rnn": "양방향 RNN", "lstm": "LSTM", "gru": "GRU",
          "cnn": "1D CNN", "seq2seq": "Seq2Seq", "seq2seq_attention": "Seq2Seq + 어텐션", "transformer": "Transformer"}
MODELS = {LABELS[a]: {"group": "딥러닝", "fn": deep_model,
                      "grid": [{"arch": a, "hidden": h, "epochs": e} for h, e in product([16, 32], [60, 150])]} for a in ARCH}

if __name__ == "__main__":
    run_models("deep", MODELS, stage_from_args())
