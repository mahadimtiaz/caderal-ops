# Roll number: [roll number]   Date: 2026-12-29   (written with help from Claude, an AI assistant)
"""Steps 7.1 to 7.4: k-Means, cluster label as a feature, PCA and t-SNE, DBSCAN. Training data; validation only for scoring."""
from common import *
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
tr, va = load("train"), load("validation"); P = prep(num=[], cat=[]).fit(tr); X, V = P.transform(tr).toarray(), P.transform(va).toarray(); r = {}
ks = list(range(2, 9)); KM = {k: KMeans(k, n_init=3 if QUICK else 10, random_state=SEED).fit(X) for k in ks}; r["inertia"] = [KM[k].inertia_ for k in ks]; r["sil"] = [silhouette_score(X, KM[k].labels_) for k in ks]
for nm, v, l in (("7_1_elbow.png", r["inertia"], "Inertia"), ("7_1_silhouette.png", r["sil"], "Silhouette")): f, a = plt.subplots(figsize=(6, 3.5)); a.plot(ks, v, "o-", color=BLUE, lw=2); a.set(xlabel="k", ylabel=l); savefig(nm)
k = ks[int(np.argmax(r["sil"]))]; km = KM[k]; r["k"] = k; r["ari"] = adjusted_rand_score(tr.label, km.labels_); prof = pd.crosstab(km.labels_, tr.label)[LABELS]; prof["median_words"] = tr.groupby(km.labels_).n_words.median(); r["profile"] = prof.reset_index().values.tolist(); print(f"  best silhouette k={k}; agreement with labels (ARI) {r['ari']:.3f}\n", prof)
fit = lambda A, B: scores(va.label, LogisticRegression(max_iter=3000).fit(A, tr.label).predict(B)); one = lambda m, Z: np.eye(k)[m.predict(Z)]
r["without"] = fit(X, V); r["with"] = fit(np.hstack([X, one(km, X)]), np.hstack([V, one(km, V)]))
log("7.2", "Logistic regression", "text only", "validation", "macro_f1", r["without"]["macro_f1"]); log("7.2", "Logistic regression", f"text + cluster label (k={k})", "validation", "macro_f1", r["with"]["macro_f1"])
pc = PCA(random_state=SEED).fit(X); cum = pc.explained_variance_ratio_.cumsum(); n90 = int((cum < .9).sum() + 1); r["features"] = X.shape[1]; r["n90"] = n90; r["pca"] = fit(pc.transform(X)[:, :n90], pc.transform(V)[:, :n90]); log("7.3", "Logistic regression", f"PCA, {n90} components (90% of variance)", "validation", "macro_f1", r["pca"]["macro_f1"])
f, a = plt.subplots(figsize=(7, 3.5)); a.plot(range(1, len(cum) + 1), cum, color=BLUE, lw=2); a.axhline(.9, ls=":", color="grey"); a.set(xlabel="Components", ylabel="Variance kept"); savefig("7_3_pca_curve.png")
ts = TSNE(2, perplexity=30, random_state=SEED, init="pca", learning_rate="auto").fit_transform(X)
for nm, Z in (("7_3_pca_2d.png", pc.transform(X)[:, :2]), ("7_3_tsne.png", ts)):
    f, a = plt.subplots(2, 3, figsize=(11, 6.5), sharex=True, sharey=True)
    for x, l in zip(a.flat, LABELS): x.scatter(*Z.T, s=8, color="#dde2e8"); m = (tr.label == l).values; x.scatter(*Z[m].T, s=10, color=BLUE); x.set_title(l)
    savefig(nm)
d = np.sort(NearestNeighbors(n_neighbors=5).fit(X).kneighbors(X)[0][:, -1]); r["dbscan"] = []
for eps in (.7, .8, .9, 1.0, 1.1): q = DBSCAN(eps=eps, min_samples=5).fit_predict(X); r["dbscan"].append(dict(eps=eps, clusters=len(set(q) - {-1}), noise=float((q == -1).mean()), ari=adjusted_rand_score(tr.label, q))); print("  DBSCAN", r["dbscan"][-1])
save("task7", r)
