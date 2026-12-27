"""CNN-BiLSTM-CTC pada SAQR. Colab (GPU T4):
   !wget -O saqr.zip "https://zenodo.org/records/21800019/files/SAQR_Dataset.zip?download=1"
   !unzip -q saqr.zip -d data && python train_saqr.py
"""
import json, random, re, time, unicodedata
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED, H, W, BATCH, EPOCHS, PATIENCE, MIN_EPOCHS = 42, 64, 1024, 16, 100, 15, 100
DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = Path("results"); OUT.mkdir(exist_ok=True)

def norm(s): return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(s))).strip()

man = next(p for p in Path("data").rglob("manifest.csv") if "__MACOSX" not in str(p))
ROOT = man.parent
df = pd.read_csv(man).dropna(subset=["text", "hw_path"])
df["text"] = df.text.map(norm)
df = df[(df.text != "") & df.split.isin(["train", "val", "test"])]
parts = {s: df[df.split == s].reset_index(drop=True) for s in ["train", "val", "test"]}
ids = [set(p.student_id) for p in parts.values()]
assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "Penulis bocor antarsplit"
chars = sorted(set("".join(parts["train"].text)))
c2i = {c: i + 1 for i, c in enumerate(chars)}          # 0 = blank CTC
i2c = {i: c for c, i in c2i.items()}

aug = T.Compose([T.RandomAffine(2, translate=(.01, .04), scale=(.92, 1.05), shear=4, fill=255),
                 T.ColorJitter(.3, .3)])

class Lines(Dataset):
    def __init__(s, d, augment): s.d, s.augment = d, augment
    def __len__(s): return len(s.d)
    def __getitem__(s, i):
        r = s.d.iloc[i]
        im = Image.open(ROOT / "hw" / Path(r.hw_path).name).convert("L")
        im = ImageOps.mirror(im)          # Arab dibaca kanan->kiri; CTC berjalan kiri->kanan
        if s.augment: im = aug(im)
        w = max(1, min(W, round(im.width * H / im.height)))
        canvas = Image.new("L", (W, H), 255); canvas.paste(im.resize((w, H)), (0, 0))
        x = (torch.from_numpy(1 - np.asarray(canvas, np.float32) / 255)).unsqueeze(0)
        return x, r.text

class CRNN(nn.Module):
    def __init__(s, n_cls, layers):
        super().__init__()
        def block(a, b, pool):
            return nn.Sequential(nn.Conv2d(a, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b),
                                 nn.ReLU(), nn.MaxPool2d(pool))
        s.cnn = nn.Sequential(block(1, 32, 2), block(32, 64, 2),
                              block(64, 128, (2, 1)), block(128, 256, (2, 1)))
        s.rnn = nn.LSTM(256 * 4, 256, layers, bidirectional=True, batch_first=True,
                        dropout=.3 if layers > 1 else 0)
        s.head = nn.Sequential(nn.Dropout(.3), nn.Linear(512, n_cls))
    def forward(s, x):
        f = s.cnn(x).permute(0, 3, 1, 2).flatten(2)     # (B, 256 langkah, 1024)
        return s.head(s.rnn(f)[0]).log_softmax(2)

def edit(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]

def decode(logp):
    out = []
    for seq in logp.argmax(2).cpu().tolist():
        out.append("".join(i2c[k] for j, k in enumerate(seq) if k and (j == 0 or k != seq[j - 1])))
    return out

@torch.no_grad()
def evaluate(model, loader):
    model.eval(); refs, hyps = [], []
    for x, t in loader:
        hyps += decode(model(x.to(DEV))); refs += list(t)
    cer = sum(edit(r, h) for r, h in zip(refs, hyps)) / sum(map(len, refs))
    wer = sum(edit(r.split(), h.split()) for r, h in zip(refs, hyps)) / sum(len(r.split()) for r in refs)
    return cer, wer, refs, hyps

def run(name, layers, augment):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    tr = DataLoader(Lines(parts["train"], augment), BATCH, shuffle=True, num_workers=2)
    va, te = (DataLoader(Lines(parts[k], False), BATCH, num_workers=2) for k in ["val", "test"])
    model = CRNN(len(chars) + 1, layers).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    best, wait, hist, t0 = 1e9, 0, [], time.time()
    for ep in range(1, EPOCHS + 1):
        model.train(); total = 0
        for x, t in tr:
            lp = model(x.to(DEV))
            y = torch.tensor([c2i[c] for s in t for c in s])
            loss = ctc(lp.permute(1, 0, 2), y, torch.full((len(t),), lp.size(1)),
                       torch.tensor([len(s) for s in t]))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5); opt.step()
            total += loss.item() * len(t)
        sch.step()
        cer, wer, *_ = evaluate(model, va)
        hist.append(dict(epoch=ep, loss=total / len(parts["train"]), val_cer=cer, val_wer=wer))
        print(name, hist[-1], flush=True)
        if cer < best: best, wait = cer, 0; torch.save(model.state_dict(), OUT / f"{name}.pt")
        else: wait += 1
        if ep >= MIN_EPOCHS and wait >= PATIENCE: break
    model.load_state_dict(torch.load(OUT / f"{name}.pt"))
    cer, wer, refs, hyps = evaluate(model, te)
    pd.DataFrame(dict(reference=refs, prediction=hyps)).to_csv(OUT / f"pred_{name}.csv", index=False)
    pd.DataFrame(hist).to_csv(OUT / f"history_{name}.csv", index=False)
    return dict(model=name, params=sum(p.numel() for p in model.parameters()), epochs=len(hist),
                val_cer=best, test_cer=cer, test_wer=wer, minutes=(time.time() - t0) / 60), hist

info = {k: dict(lines=len(v), writers=int(v.student_id.nunique())) for k, v in parts.items()}
info["charset"] = len(chars); print(info)
res, plt_data = [], {}
for name, layers, a in [("A_1bilstm", 1, False), ("B_2bilstm", 2, False), ("C_2bilstm_aug", 2, True)]:
    done = OUT / f"done_{name}.json"              # lewati model yang sudah selesai
    if done.exists():
        r, h = json.load(open(done)); print("Sudah ada:", name)
    else:
        r, h = run(name, layers, a); json.dump([r, h], open(done, "w"))
    res.append(r); plt_data[name] = h
    json.dump(dict(data=info, results=res), open(OUT / "results.json", "w"), indent=2)
for name, h in plt_data.items():
    plt.plot([e["epoch"] for e in h], [e["val_cer"] for e in h], label=name)
plt.xlabel("Epoch"); plt.ylabel("CER validasi"); plt.legend(); plt.tight_layout()
plt.savefig(OUT / "val_cer.png", dpi=200)
print(pd.DataFrame(res))

# Grafik loss latih
plt.clf()
for name, h in plt_data.items():
    plt.plot([e["epoch"] for e in h], [e["loss"] for e in h], label=name)
plt.xlabel("Epoch"); plt.ylabel("Loss latih (CTC)"); plt.legend(); plt.tight_layout()
plt.savefig(OUT / "loss.png", dpi=200)

# Analisis kesalahan pada data uji
from collections import Counter
from difflib import SequenceMatcher
def cer_of(d):
    return sum(edit(a, b) for a, b in zip(d.reference, d.prediction)) / max(1, d.reference.str.len().sum())
seen, report = set(parts["train"].text), {}
for name in plt_data:
    d = pd.read_csv(OUT / f"pred_{name}.csv", keep_default_na=False)
    ops = Counter()
    for a, b in zip(d.reference, d.prediction):
        for tag, i, j, k, l in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if tag != "equal": ops[(tag, a[i:j], b[k:l])] += 1
    s_mask = d.reference.isin(seen)
    d["cer"] = [edit(a, b) / max(1, len(a)) for a, b in zip(d.reference, d.prediction)]
    d.sort_values("cer").to_csv(OUT / f"errors_{name}.csv", index=False)
    group = pd.qcut(d.reference.str.len().rank(method="first"), 3, labels=["pendek", "sedang", "panjang"])
    report[name] = dict(
        kalimat_ada_di_train=dict(n=int(s_mask.sum()), cer=cer_of(d[s_mask])),
        kalimat_baru=dict(n=int((~s_mask).sum()), cer=cer_of(d[~s_mask])),
        cer_per_panjang={g: cer_of(d[group == g]) for g in ["pendek", "sedang", "panjang"]},
        baris_tepat=float((d.reference == d.prediction).mean()),
        kesalahan_tersering=[dict(jenis=t, asli=a, prediksi=b, jumlah=n) for (t, a, b), n in ops.most_common(20)])
json.dump(report, open(OUT / "analysis.json", "w"), ensure_ascii=False, indent=2)
print("Selesai. Lihat", OUT / "analysis.json")
