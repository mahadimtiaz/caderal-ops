# Roll number: [roll number]   Date: 2026-12-29   (written with help from Claude, an AI assistant)
"""Steps 5.1 to 5.4: metrics, confusion matrix by hand, ROC and precision-recall curves, settings, interpretation."""
from common import *
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, precision_recall_curve, auc, average_precision_score
tr, va = load("train"), load("validation"); p = pipeline().fit(tr, tr.label); y = va.label.values; h = p.predict(va); pr = p.predict_proba(va); cl = list(p.classes_)
r = {"metrics": scores(y, h), "report": classification_report(y, h, output_dict=True)}; print(classification_report(y, h, digits=3))
for m, v in r["metrics"].items(): log("5.1", "Logistic regression", "C=1, full pipeline", "validation", m, v)
M = np.zeros((6, 6), int)
for t, q in zip(y, h): M[LABELS.index(t), LABELS.index(q)] += 1
r["cm"] = M.tolist(); r["cm_matches"] = bool((M == confusion_matrix(y, h, labels=LABELS)).all()); print("  hand-built matrix matches scikit-learn:", r["cm_matches"])
f, a = plt.subplots(figsize=(7, 5.4)); a.imshow(M, cmap="Blues")
for i in range(6):
    for j in range(6): a.text(j, i, M[i, j], ha="center", va="center", color="white" if M[i, j] > M.max() / 2 else "black")
a.set(xticks=range(6), yticks=range(6), xlabel="Predicted", ylabel="True"); a.set_xticklabels([l.replace("_", "\n") for l in LABELS], fontsize=9); a.set_yticklabels(LABELS); savefig("5_2_confusion.png")
f, a = plt.subplots(2, 6, figsize=(17, 6), sharey=True); r["auc"], r["ap"] = {}, {}
for k, l in enumerate(LABELS):
    s = pr[:, cl.index(l)]; fp, tp, _ = roc_curve(y == l, s); pc, rc, _ = precision_recall_curve(y == l, s); r["auc"][l] = auc(fp, tp); r["ap"][l] = average_precision_score(y == l, s)
    a[0, k].plot(fp, tp, color=BLUE, lw=2); a[0, k].plot([0, 1], [0, 1], ":", color=GREY); a[0, k].set_title(f"{l}\nAUC {r['auc'][l]:.3f}", fontsize=10); a[1, k].plot(rc, pc, color=BLUE, lw=2); a[1, k].set_title(f"AP {r['ap'][l]:.3f}", fontsize=10); a[1, k].set_xlabel("Recall"); a[0, k].set_xlabel("False positive rate")
a[0, 0].set_ylabel("True positive rate"); a[1, 0].set_ylabel("Precision"); savefig("5_2_curves.png")
r["settings"] = []
for ng in ((1, 1), (1, 2)):
    for C in (.01, .1, 1, 10, 100): s = scores(y, pipeline(C=C, ngram=ng).fit(tr, tr.label).predict(va)); r["settings"].append(dict(ngram=ng[1], C=C, **s)); log("5.3", "Logistic regression", f"C={C}, ngrams 1-{ng[1]}", "validation", "macro_f1", s["macro_f1"])
f, a = plt.subplots(figsize=(7, 3.8))
for ng, c in ((1, GREY), (2, BLUE)): z = [q for q in r["settings"] if q["ngram"] == ng]; a.plot([q["C"] for q in z], [q["macro_f1"] for q in z], "o-", color=c, lw=2, label="single words" if ng == 1 else "words and pairs")
a.set(xscale="log", xlabel="C (larger = weaker penalty)", ylabel="Validation macro-F1"); a.legend(frameon=False); savefig("5_3_settings.png")
names = p[0].get_feature_names_out(); co = p[1].coef_; r["top"] = {}
f, a = plt.subplots(2, 3, figsize=(13, 7))
for x, l in zip(a.flat, LABELS): w = co[cl.index(l)]; i = np.argsort(w)[-8:]; nm = [names[k].split("__")[1] for k in i]; r["top"][l] = nm[::-1]; x.barh(nm, w[i], color=BLUE); x.set_title(l)
f.supxlabel("Weight"); savefig("5_4_weights.png"); print(r["top"]); save("task5", r)
