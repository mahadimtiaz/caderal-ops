# Roll number: [roll number]   Date: 2026-12-29   (written with help from Claude, an AI assistant)
"""Steps 9.1 and 9.2: score the sealed test set and the hand-written set with the final model, then study the mistakes."""
from common import *
import hashlib, joblib
from sklearn.dummy import DummyClassifier
from sklearn.metrics import recall_score, precision_score
t1 = json.loads((OUT / "task1.json").read_text()); al = pd.concat([load("train"), load("validation")], ignore_index=True); m = joblib.load((OUT if QUICK else MODELS) / "final_model.joblib"); dm = DummyClassifier(strategy="most_frequent").fit(al, al.label); r = {}
import torch, torch.nn as nn
ck = torch.load((OUT if QUICK else MODELS) / "network.pt"); net = nn.Sequential(nn.Linear(ck["inputs"], 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 6)); net.load_state_dict(ck["state"]); P = prep().fit(load("train"))
for n in ("test", "handwritten"):
    assert hashlib.sha256((DATA / f"{n}.csv").read_bytes()).hexdigest() == t1["sha"][n], "file changed since it was sealed"
    d = load(n); h = m.predict(d)
    with torch.no_grad(): q = [LABELS[i] for i in net(torch.tensor(np.asarray(P.transform(d).todense(), "float32"))).argmax(1)]
    r[n] = dict(rows=len(d), final=scores(d.label, h), dummy=scores(d.label, dm.predict(d)), network=scores(d.label, q), recall=dict(zip(LABELS, recall_score(d.label, h, labels=LABELS, average=None))), precision=dict(zip(LABELS, precision_score(d.label, h, labels=LABELS, average=None, zero_division=0))))
    for k in ("dummy", "final", "network"):
        for mm, v in r[n][k].items(): log("9.1", {"dummy": "Dummy (most frequent class)", "final": "Logistic regression (final)", "network": "PyTorch network 64-32"}[k], "chosen before testing", n, mm, v)
    pr = m.predict_proba(d).max(1); band = pd.cut(d.n_words, [0, 5, 10, 99], labels=["1-5 words", "6-10 words", "11+ words"]); r[n]["by_length"] = {str(k): [int(len(v)), float((v.label == h[v.index]).mean())] for k, v in d.groupby(band, observed=True)}
    bad = d.assign(pred=h, conf=pr)[h != d.label.values].sort_values("conf", ascending=False); r[n]["wrong"] = int(len(bad)); r[n]["worst"] = bad[["text", "label", "pred", "conf"]].head(8).values.tolist(); r[n]["pairs"] = [[a, b, int(c)] for (a, b), c in bad.groupby(["label", "pred"]).size().sort_values(ascending=False).items()][:6]
    print(n, json.dumps(r[n], indent=1, default=float))
f, a = plt.subplots(figsize=(8, 4)); x = np.arange(6)[::-1]; a.barh(x + .2, [r["test"]["recall"][l] for l in LABELS], .36, color=GREY, label="template test set"); a.barh(x - .2, [r["handwritten"]["recall"][l] for l in LABELS], .36, color=BLUE, label="hand-written set"); a.set_yticks(x); a.set_yticklabels(LABELS); a.set(xlabel="Recall", xlim=(0, 1)); a.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.18), ncol=2); savefig("9_2_recall.png"); save("task9", r)
