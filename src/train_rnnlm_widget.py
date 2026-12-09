"""widgets/rnnlm.html 用の小さな RNNLM を学習し、重みを HTML に書き込む。

使い方: python3 src/train_rnnlm_widget.py
"""

import json
import re
from pathlib import Path

import torch
from torch import nn

EMB, HID = 4, 8
HTML = Path(__file__).resolve().parents[1] / "widgets" / "rnnlm.html"

VERB = {"映画": "見る", "本": "読む", "音楽": "聞く", "コーヒー": "飲む", "パン": "食べる"}
# 主語ごとの目的語の出現回数(確率分布に差をつける)
PREF = {
    "私": {"映画": 5, "本": 2, "音楽": 1, "コーヒー": 1, "パン": 1},
    "彼": {"映画": 1, "本": 1, "音楽": 2, "コーヒー": 5, "パン": 1},
    "彼女": {"映画": 1, "本": 5, "音楽": 2, "コーヒー": 1, "パン": 1},
}


def corpus():
    for subj, objects in PREF.items():
        for obj, count in objects.items():
            for _ in range(count):
                yield ["<BOS>", subj, "は", obj, "を", VERB[obj], "。"]
                yield ["<BOS>", subj, "は", obj, "が", "好き", "。"]


def main():
    torch.manual_seed(0)
    sentences = list(corpus())
    vocab = list(dict.fromkeys(w for s in sentences for w in s))
    ids = torch.tensor([[vocab.index(w) for w in s] for s in sentences])
    x, y = ids[:, :-1], ids[:, 1:]

    emb = nn.Embedding(len(vocab), EMB)
    rnn = nn.RNN(EMB, HID, batch_first=True)
    out = nn.Linear(HID, len(vocab))
    params = [*emb.parameters(), *rnn.parameters(), *out.parameters()]
    optimizer = torch.optim.Adam(params, lr=0.02, weight_decay=1e-4)
    for _ in range(1500):
        logits = out(rnn(emb(x))[0])
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    def values(t):
        return [[round(v, 4) for v in row] if isinstance(row, list) else round(row, 4)
                for row in t.detach().tolist()]

    model = {
        "vocab": vocab,
        "E": values(emb.weight),
        "Wx": values(rnn.weight_ih_l0),
        "Wh": values(rnn.weight_hh_l0),
        "b": values(rnn.bias_ih_l0 + rnn.bias_hh_l0),
        "Wo": values(out.weight),
        "bo": values(out.bias),
    }
    line = "const MODEL = " + json.dumps(model, ensure_ascii=False, separators=(",", ":")) + ";"
    html = HTML.read_text(encoding="utf-8")
    html, n = re.subn(r"^const MODEL = .*;$", lambda _: line, html, flags=re.M)
    assert n == 1
    HTML.write_text(html, encoding="utf-8")
    print(f"loss={loss.item():.3f} vocab={len(vocab)}")


if __name__ == "__main__":
    main()
