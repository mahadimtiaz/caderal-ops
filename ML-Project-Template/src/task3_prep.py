# Roll number: [roll number]   Date: 2026-12-29   (written with help from Claude, an AI assistant)
"""Steps 3.1 to 3.6: verify the seal, outliers, encoding, features, pipeline, leak experiment."""
from common import *
import hashlib, joblib
from sklearn.model_selection import StratifiedKFold, cross_val_score
tr, va = load("train"), load("validation"); r = {}
t1 = json.loads((OUT / "task1.json").read_text()); now = hashlib.sha256((DATA / "test.csv").read_bytes()).hexdigest()
print("3.1 test checksum unchanged:", now == t1["sha"]["test"]); assert now == t1["sha"]["test"]
q1, q3 = tr.n_chars.quantile([.25, .75]); lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
out = lambda d: int(((d.n_chars < lo) | (d.n_chars > hi)).sum())
cap = lambda d: d.assign(n_chars=d.n_chars.clip(lo, hi)); r["outliers"] = dict(before=out(tr), after=out(cap(tr)), missing_before=int(tr[NUM].isna().sum().sum()), missing_after=0)
print("3.2", r["outliers"])
fit = lambda p, a, b: scores(b.label, p.fit(a, a.label).predict(b))
r["capped"] = fit(pipeline(), cap(tr), cap(va)); r["not_capped"] = fit(pipeline(), tr, va)
for k in ("capped", "not_capped"): log("3.2", "Logistic regression", f"n_chars {k}", "validation", "macro_f1", r[k]["macro_f1"])
X = prep().fit(tr); shape = X.transform(tr).shape; r["shape"] = shape
print("3.3 columns after encoding:", shape, list(X.named_transformers_["cat"].get_feature_names_out()))
sc = X.named_transformers_["num"].transform(tr[NUM]); print("    scaled means", sc.mean(0).round(3), "stds", sc.std(0).round(3))
tb, vb = [d.assign(length_band=pd.cut(d.n_words, [0, 3, 8, 14, 999], labels=["1-3", "4-8", "9-14", "15+"]).astype(str)) for d in (tr, va)]
r["features"] = {"text only": fit(pipeline(num=[], cat=[]), tr, va), "text + new features": r["not_capped"], "text + new features + length bands": fit(pipeline(cat=["opening", "length_band"]), tb, vb), "new features only": fit(pipeline(text=False), tr, va)}
for k, v in r["features"].items(): log("3.4", "Logistic regression", k, "validation", "macro_f1", v["macro_f1"])
p = pipeline().fit(tr, tr.label); f = OUT / "pipeline_check.joblib"; joblib.dump(p, f); same = bool((joblib.load(f).predict(va) == p.predict(va)).all()); r["reload_same"] = same
print("3.5 reloaded pipeline gives the same predictions:", same)
al = pd.concat([tr, va]); a = cross_val_score(pipeline(), al, al.label, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring="f1_macro"); b = cross_val_score(pipeline(), al, al.label, groups=al.template, cv=cv5(), scoring="f1_macro")
r["leak"] = dict(leaky=a.mean(), leaky_sd=a.std(), clean=b.mean(), clean_sd=b.std())
log("3.6", "Logistic regression", "LEAK: same templates in both folds", "5-fold CV", "macro_f1", a.mean()); log("3.6", "Logistic regression", "no leak: folds split by template", "5-fold CV", "macro_f1", b.mean())
save("task3", r)
