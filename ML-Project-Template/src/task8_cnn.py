# Roll number: [roll number]   Date: 2026-12-29   (written with help from Claude, an AI assistant)
"""Steps 8.5 to 8.7, 8.9, 8.10: Fashion-MNIST (five classes), CNN on the laptop, ResNet18 transfer learning, mistakes."""
from common import *
os.environ["TORCH_HOME"] = str(DATA / "raw")          # keep downloads inside data/raw
import torch, torch.nn as nn, torchvision as tv
torch.manual_seed(SEED); torch.set_num_threads(4); C = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat"]; r = {}
D = ROOT / "data" / "raw"; A, B = [tv.datasets.FashionMNIST(D, train=t, download=True) for t in (True, False)]
def five(d): m = d.targets < 5; return d.data[m].float().unsqueeze(1) / 255, d.targets[m]
X, y = five(A); T, t = five(B); i = torch.randperm(len(X)); nv = 5000; vi, ti = i[:nv], i[nv:]
if QUICK: ti, vi, T, t = ti[:3000], vi[:1000], T[:1000], t[:1000]
Xv, yv, X, y = X[vi], y[vi], X[ti], y[ti]; r["counts"] = {n: [int((q == k).sum()) for k in range(5)] for n, q in (("train", y), ("validation", yv), ("test", t))}; print("  counts", r["counts"])
f, a = plt.subplots(5, 8, figsize=(9, 6))
for k in range(5):
    for j, q in enumerate(torch.where(y == k)[0][:8]): a[k, j].imshow(X[q, 0], cmap="gray_r"); a[k, j].set(xticks=[], yticks=[]); j or a[k, j].set_ylabel(C[k], fontsize=9)
savefig("8_5_images.png")


def cnn(): return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(32 * 7 * 7, 64), nn.ReLU(), nn.Linear(64, 5))
z = X[:1]; r["shapes"] = [["input", list(z.shape)]]
for l in cnn(): z = l(z); r["shapes"].append([l.__class__.__name__, list(z.shape)])
print("  shapes", r["shapes"])
def acc(m, X, y):
    m.eval()
    with torch.no_grad(): p = torch.cat([m(b).argmax(1) for b in X.split(500)])
    return (p == y).float().mean().item(), p
def train(m, X, y, Xv, yv, ep, lr=1e-3):
    o = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr); h, best, st = [], 0, None; t0 = time.time()
    for e in range(ep):
        m.train(); L = 0
        for b in torch.randperm(len(X)).split(64): o.zero_grad(); l = nn.functional.cross_entropy(m(X[b]), y[b]); l.backward(); o.step(); L += l.item() * len(b)
        v = acc(m, Xv, yv)[0]; h.append([L / len(X), v]); print(f"  epoch {e+1}: loss {h[-1][0]:.3f}, validation accuracy {v:.4f}", flush=True)
        if v > best: best, st = v, {k: q.clone() for k, q in m.state_dict().items()}
    m.load_state_dict(st); return h, best, (time.time() - t0) / ep
M = cnn(); r["params"] = sum(p.numel() for p in M.parameters()); h, v, s = train(M, X, y, Xv, yv, 2 if QUICK else 6); r["cnn"] = dict(hist=h, val=v, sec_per_epoch=s); print(f"  {s:.1f} s per epoch on this laptop's processor"); log("8.7", "CNN (2 conv layers)", f"{len(X)} images, {len(h)} epochs, best kept", "Fashion-MNIST validation", "accuracy", v, f"{s:.1f} s per epoch on CPU")
torch.save(M.state_dict(), (OUT if QUICK else MODELS) / "cnn.pt")
f, a = plt.subplots(1, 2, figsize=(10, 3.6)); e = range(1, len(h) + 1); a[0].plot(e, [q[0] for q in h], "o-", color=BLUE); a[0].set(xlabel="Epoch", ylabel="Training loss"); a[1].plot(e, [q[1] for q in h], "o-", color=BLUE); a[1].set(xlabel="Epoch", ylabel="Validation accuracy"); savefig("8_7_cnn_curves.png")
n = 500 if QUICK else 5000; torch.manual_seed(SEED); small = cnn(); hs, vs, _ = train(small, X[:n], y[:n], Xv, yv, 3 if QUICK else 10)
R = tv.models.resnet18(weights=tv.models.ResNet18_Weights.IMAGENET1K_V1); R.fc = nn.Identity(); R.eval(); mu, sd = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
def feats(X):
    with torch.no_grad(): return torch.cat([R((nn.functional.interpolate(b, 96, mode="bilinear").repeat(1, 3, 1, 1) - mu) / sd) for b in X.split(100)])
t0 = time.time(); Fx, Fv, Ft = feats(X[:n]), feats(Xv), feats(T); r["feature_seconds"] = time.time() - t0; hd = nn.Linear(512, 5); hr, vr, _ = train(hd, Fx, y[:n], Fv, yv, 3 if QUICK else 10)
r["transfer"] = dict(n=n, cnn_val=vs, resnet_val=vr, cnn_hist=hs, resnet_hist=hr); log("8.9", "CNN (2 conv layers)", f"{n} images", "Fashion-MNIST validation", "accuracy", vs); log("8.9", "ResNet18, frozen, new last layer", f"{n} images, 96x96", "Fashion-MNIST validation", "accuracy", vr)
f, a = plt.subplots(figsize=(7, 3.8)); e = range(1, len(hs) + 1); a.plot(e, [q[1] for q in hs], "o-", color=GREY, lw=2, label="own CNN"); a.plot(e, [q[1] for q in hr], "o-", color=BLUE, lw=2, label="ResNet18"); a.set(xlabel="Epoch", ylabel="Validation accuracy"); a.legend(frameon=False); savefig("8_9_transfer.png")
ta, p = acc(M, T, t); r["test"] = dict(cnn_full=ta, cnn_small=acc(small, T, t)[0], resnet_small=acc(hd, Ft, t)[0]); r["cm"] = [[int(((t == i) & (p == j)).sum()) for j in range(5)] for i in range(5)]
for k, q in r["test"].items(): log("8.10", k, "chosen on validation", "Fashion-MNIST test", "accuracy", q)
w = torch.where(p != t)[0]; f, a = plt.subplots(2, 6, figsize=(11, 4.4))
for x, q in zip(a.flat, w[:12]): x.imshow(T[q, 0], cmap="gray_r"); x.set(xticks=[], yticks=[]); x.set_title(f"{C[t[q]]}\nas {C[p[q]]}", fontsize=8)
savefig("8_10_mistakes.png"); save("task8_cnn", r)
