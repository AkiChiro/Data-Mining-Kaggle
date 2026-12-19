"""Fine-tune a small pretrained encoder (mean pooling + linear head) to regress the rating from
"<venue>: <title>". Used inside CV (OOF) and for the final fit.
Usage (CV): python src/finetune.py cv <model> <seed> <out.npy> [epochs] [lr]
       (full): python src/finetune.py full <model> <seed> <out.npy> [epochs] [lr]"""
import sys, time; sys.path.insert(0, "src")
import numpy as np, pandas as pd, torch, random
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from io_utils import load_train, load_test
from features import add_basic
from cv import folds
torch.set_num_threads(2)


def text(df):
    return (df.venue.str.upper() + ": " + df.title.str.replace("&apos;", "'").str.strip()).tolist()


class Reg(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name)
        self.head = torch.nn.Linear(self.enc.config.hidden_size, 1)

    def forward(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).float()
        return self.head((h * m).sum(1) / m.sum(1)).squeeze(-1)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def fit_predict(name, tr_text, tr_y, ap_text, seed=0, epochs=4, lr=4e-5, bs=32, max_len=48):
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(name)
    model = Reg(name)
    enc = lambda t: tok(t, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    y = torch.tensor((np.asarray(tr_y, float) - 2.5) / 1.4, dtype=torch.float32)
    opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": lr},
                             {"params": model.head.parameters(), "lr": 1e-3}], weight_decay=0.01)
    n = len(tr_text); steps = epochs * ((n + bs - 1) // bs)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    model.train()
    for ep in range(epochs):
        perm = np.random.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]; b = enc([tr_text[j] for j in idx])
            loss = torch.nn.functional.mse_loss(model(b["input_ids"], b["attention_mask"]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(ap_text), 128):
            b = enc(ap_text[i:i + 128]); out.append(model(b["input_ids"], b["attention_mask"]).numpy())
    return np.concatenate(out) * 1.4 + 2.5


if __name__ == "__main__":
    mode, name, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    lr = float(sys.argv[6]) if len(sys.argv) > 6 else 4e-5
    tr = add_basic(load_train("data/train.csv")).reset_index(drop=True)
    t0 = time.time()
    if mode == "cv":
        pred = np.zeros(len(tr))
        for k, (ti, vi) in enumerate(folds(tr, 5, seed)):
            a, b = tr.iloc[ti], tr.iloc[vi]
            pred[vi] = fit_predict(name, text(a), a.Label.values, text(b), seed=seed, epochs=epochs, lr=lr)
            print(f"fold {k} done {time.time() - t0:.0f}s", flush=True)
        np.save(out, pred)
    else:
        te = add_basic(load_test("data/test.csv")).reset_index(drop=True)
        pred = fit_predict(name, text(tr), tr.Label.values, text(te), seed=seed, epochs=epochs, lr=lr)
        np.save(out, {"id": te.id.values, "pred": pred}, allow_pickle=True)
    print("done", f"{time.time() - t0:.0f}s")
