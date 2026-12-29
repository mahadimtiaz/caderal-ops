# Roll number: [roll number]   Date: 2026-12-29   (written with help from Claude, an AI assistant)
"""Steps 8.3 and 8.4: the same network in PyTorch, and the comparison with logistic regression."""
from common import *
import torch, torch.nn as nn
torch.manual_seed(SEED); torch.set_num_threads(4)
tr, va = load("train"), load("validation"); P = prep().fit(tr); X, V = [torch.tensor(np.asarray(P.transform(d).todense(), "float32")) for d in (tr, va)]; y, w = [torch.tensor([LABELS.index(l) for l in d.label]) for d in (tr, va)]
net = nn.Sequential(nn.Linear(X.shape[1], 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 6)); opt = torch.optim.Adam(net.parameters(), 1e-3); ce = nn.CrossEntropyLoss(); H = {"train": [], "val": []}
for e in range(5 if QUICK else 40):
    net.train(); tot = 0
    for i in torch.randperm(len(X)).split(32): opt.zero_grad(); l = ce(net(X[i]), y[i]); l.backward(); opt.step(); tot += l.item() * len(i)
    net.eval()
    with torch.no_grad(): H["train"].append(tot / len(X)); H["val"].append(ce(net(V), w).item())
with torch.no_grad(): s = scores(w, net(V).argmax(1))
for k, v in s.items(): log("8.3", "PyTorch network 64-32", "dropout 0, lr 0.001", "validation", k, v)
ck = (OUT if QUICK else MODELS) / "network.pt"; torch.save(dict(state=net.state_dict(), inputs=X.shape[1], labels=LABELS), ck)
f, a = plt.subplots(figsize=(7, 3.8)); a.plot(H["train"], color=GREY, lw=2, label="training"); a.plot(H["val"], color=BLUE, lw=2, label="validation"); a.set(xlabel="Epoch", ylabel="Loss"); a.legend(frameon=False); savefig("8_3_torch_curves.png")
lr = scores(va.label, pipeline().fit(tr, tr.label).predict(va)); print("  8.4 network", s, "| logistic regression", lr); seeds = []                                                     # does the starting point matter? same network, other seeds
for sd in range(2 if QUICK else 5):
    torch.manual_seed(sd); m = nn.Sequential(nn.Linear(X.shape[1], 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 6)); o = torch.optim.Adam(m.parameters(), 1e-3)
    for e in range(5 if QUICK else 40):
        for i in torch.randperm(len(X)).split(32): o.zero_grad(); ce(m(X[i]), y[i]).backward(); o.step()
    with torch.no_grad(): seeds.append(scores(w, m(V).argmax(1))["macro_f1"])
print("  validation macro-F1 with other seeds:", np.round(seeds, 3)); log("8.3", "PyTorch network 64-32", "mean of seeds 0 to 4", "validation", "macro_f1", np.mean(seeds), f"lowest {min(seeds):.3f}, highest {max(seeds):.3f}")
save("task8_torch", dict(seeds=seeds, net=s, logreg=lr, params=sum(p.numel() for p in net.parameters()), hist=H))
