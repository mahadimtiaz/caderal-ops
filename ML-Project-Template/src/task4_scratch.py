# Roll number: [roll number]   Date: 2026-12-29   (written with help from Claude, an AI assistant)
"""Steps 4.1 to 4.6: dummy model, softmax (multinomial logistic) regression in NumPy, comparison with scikit-learn."""
from common import *
from sklearn.dummy import DummyClassifier
tr, va = load("train"), load("validation"); r = {}
dm = DummyClassifier(strategy="most_frequent").fit(tr, tr.label); r["dummy"] = scores(va.label, dm.predict(va)); r["dummy_class"] = str(dm.predict(va)[0])
for m, v in r["dummy"].items(): log("4.1", "Dummy (most frequent class)", r["dummy_class"], "validation", m, v)
from sklearn.model_selection import cross_val_score
al = pd.concat([tr, va], ignore_index=True); r["dummy_cv"] = {m: cross_val_score(DummyClassifier(strategy="most_frequent"), al, al.label, groups=al.template, cv=cv5(), scoring=k).mean() for m, k in (("accuracy", "accuracy"), ("macro_f1", "f1_macro"))}
for m, v in r["dummy_cv"].items(): log("4.1", "Dummy (most frequent class)", "refitted in each fold", "5-fold CV", m, v)
P = prep().fit(tr); X, V = [np.asarray(m.todense() if hasattr(m, "todense") else m) for m in (P.transform(tr), P.transform(va))]
cls = np.array(sorted(LABELS)); Y = (tr.label.values[:, None] == cls).astype(float); n = len(X)


def softmax(z): e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


def loss_grad(W, b, lam):
    p = softmax(X @ W + b); L = -np.log((p * Y).sum(1)).mean() + lam / 2 * (W ** 2).sum()
    return L, X.T @ (p - Y) / n + lam * W, (p - Y).mean(0)


W = np.zeros((X.shape[1], 6)); b = np.zeros(6); C = 1.0; lam = 1 / (C * n)     # same penalty as scikit-learn with C=1
rng = np.random.RandomState(0); W0 = rng.randn(*W.shape) * .01; _, G, _ = loss_grad(W0, b, lam); i, j, e = 3, 2, 1e-5
A, B = W0.copy(), W0.copy(); A[i, j] += e; B[i, j] -= e; num = (loss_grad(A, b, lam)[0] - loss_grad(B, b, lam)[0]) / (2 * e); r["grad_check"] = dict(formula=G[i, j], numeric=num); print("  gradient check:", r["grad_check"])
steps = 500 if QUICK else 8000; hist = []; vW, vb = np.zeros_like(W), np.zeros_like(b)
for s in range(steps):                                                          # gradient descent with momentum
    L, gW, gb = loss_grad(W, b, lam); hist.append(L); vW = .9 * vW - .1 * gW; vb = .9 * vb - .1 * gb; W += vW; b += vb
print(f"  loss {hist[0]:.4f} -> {hist[-1]:.4f} in {steps} steps"); mine = cls[(V @ W + b).argmax(1)]
sk = LogisticRegression(C=C, max_iter=10000, tol=1e-8).fit(X, tr.label); theirs = sk.predict(V)
r.update(loss_start=hist[0], loss_end=hist[-1], steps=steps, agree=float((mine == theirs).mean()), max_prob_gap=float(np.abs(softmax(V @ W + b) - sk.predict_proba(V)).max()), numpy=scores(va.label, mine), sklearn=scores(va.label, theirs))
print("  same prediction on", f"{r['agree']:.1%}", "of validation; largest probability gap", round(r["max_prob_gap"], 5))
for k in ("numpy", "sklearn"):
    for m, v in r[k].items(): log("4.6", f"Logistic regression ({k})", "C=1", "validation", m, v)
f, a = plt.subplots(figsize=(8, 3.5)); a.plot(hist, color=BLUE, lw=2); a.set(xscale="log", xlabel="Step (log scale)", ylabel="Training loss"); savefig("4_4_loss.png")
save("task4", r)
