# Roll number: [roll number]   Date: 2026-12-29   (written with help from Claude, an AI assistant)
"""Steps 6.1 to 6.4: one split against 5-fold CV, curves, grid and random search, tuning outside the pipeline, final model."""
from common import *
import joblib
from scipy.stats import loguniform
from sklearn.model_selection import cross_val_score, validation_curve, GridSearchCV, RandomizedSearchCV
tr, va = load("train"), load("validation"); al = pd.concat([tr, va], ignore_index=True); g = al.template; cv = cv5(); r = {}
one = scores(va.label, pipeline().fit(tr, tr.label).predict(va))["macro_f1"]; c = cross_val_score(pipeline(), al, al.label, groups=g, cv=cv, scoring="f1_macro"); r["single"] = one; r["cv"] = dict(mean=c.mean(), sd=c.std(), folds=c.tolist())
log("6.1", "Logistic regression", "C=1", "validation", "macro_f1", one); log("6.1", "Logistic regression", "C=1", "5-fold CV", "macro_f1", c.mean(), f"sd {c.std():.4f}")
Cs = np.logspace(-2, 2, 5 if QUICK else 9); a, b = validation_curve(pipeline(), al, al.label, param_name="model__C", param_range=Cs, groups=g, cv=cv, scoring="f1_macro"); r["val_curve"] = dict(C=Cs.tolist(), train=a.mean(1).tolist(), val=b.mean(1).tolist())
fr = [.2, .4, .6, .8, 1]; L = {k: [] for k in fr}; T = {k: [] for k in fr}      # learning curve by number of templates, so folds stay clean
for i, j in cv.split(al, al.label, g):
    for k in fr:
        rs = np.random.RandomState(SEED); keep = {t for l in LABELS for u in [sorted(set(g.iloc[i][al.label.iloc[i] == l]))] for t in rs.permutation(u)[:max(2, int(k * len(u)))]}
        q = al.iloc[[n for n in i if g[n] in keep]]; m = pipeline().fit(q, q.label); L[k].append(f1_score(al.label.iloc[j], m.predict(al.iloc[j]), average="macro")); T[k].append(f1_score(q.label, m.predict(q), average="macro"))
r["learn"] = dict(frac=fr, train=[np.mean(T[k]) for k in fr], val=[np.mean(L[k]) for k in fr])
for nm, x, t, v, lab, lg in (("6_2_validation_curve.png", Cs, a.mean(1), b.mean(1), "C (larger = weaker penalty)", True), ("6_2_learning_curve.png", fr, r["learn"]["train"], r["learn"]["val"], "Share of training templates used", False)):
    f, ax = plt.subplots(figsize=(7, 3.8)); ax.plot(x, t, "o-", color=GREY, lw=2, label="training"); ax.plot(x, v, "o-", color=BLUE, lw=2, label="cross-validated"); ax.set(xlabel=lab, ylabel="Macro-F1"); ax.legend(frameon=False); lg and ax.set_xscale("log"); savefig(nm)
t = time.time(); G = GridSearchCV(pipeline(), {"model__C": [1, 10] if QUICK else [.1, 1, 3, 10, 30, 100], "prep__text__ngram_range": [(1, 1), (1, 2)]}, cv=cv, scoring="f1_macro").fit(al, al.label, groups=g); r["grid"] = dict(best=str(G.best_params_), score=G.best_score_, seconds=time.time() - t, n=len(G.cv_results_["params"]))
t = time.time(); Rn = RandomizedSearchCV(pipeline(), {"model__C": loguniform(.05, 200), "prep__text__ngram_range": [(1, 1), (1, 2), (1, 3)], "prep__text__min_df": [1, 2]}, n_iter=4 if QUICK else 12, cv=cv, scoring="f1_macro", random_state=SEED).fit(al, al.label, groups=g); r["random"] = dict(best=str(Rn.best_params_), score=Rn.best_score_, seconds=time.time() - t, n=len(Rn.cv_results_["params"]))
for k in ("grid", "random"): log("6.3", "Logistic regression", f"{k} search: {r[k]['best']}", "5-fold CV", "macro_f1", r[k]["score"], f"{r[k]['n']} settings in {r[k]['seconds']:.0f} s")
best = G if G.best_score_ >= Rn.best_score_ else Rn; C = best.best_params_["model__C"]; Xo = clone_prep = best.best_estimator_[0].fit_transform(al); o = cross_val_score(LogisticRegression(C=C, max_iter=3000), Xo, al.label, groups=g, cv=cv, scoring="f1_macro"); r["outside"] = o.mean(); r["inside"] = best.best_score_
log("6.4", "Logistic regression", "preprocessing fitted OUTSIDE the pipeline (leak)", "5-fold CV", "macro_f1", o.mean()); log("6.4", "Logistic regression", "tuned, inside the pipeline", "5-fold CV", "macro_f1", best.best_score_)
tuned_val = scores(va.label, best.best_estimator_.__class__(best.best_estimator_.steps).fit(tr, tr.label).predict(va)); r["tuned_val"] = tuned_val
for m, v in tuned_val.items(): log("6.4", "Logistic regression", "tuned", "validation", m, v, "settings were chosen using these rows too")
acc = cross_val_score(best.best_estimator_, al, al.label, groups=g, cv=cv, scoring="accuracy"); r["tuned_cv_acc"] = acc.mean(); log("6.4", "Logistic regression", "tuned", "5-fold CV", "accuracy", acc.mean())
final = best.best_estimator_.fit(al, al.label); joblib.dump(final, (OUT if QUICK else MODELS) / "final_model.joblib"); r["final"] = str(best.best_params_); print("  final model saved:", r["final"]); save("task6", r)
