# Roll number: [roll number]   Date: 2026-12-29   (written with help from Claude, an AI assistant)
"""Steps 2.1 to 2.4: checks, summaries, plots and three hypotheses. Training data only."""
from common import *
import seaborn as sns
d = load("train")
print("missing values:", int(d.isna().sum().sum()), "| empty messages:", int((d.text.str.strip() == "").sum()))
desc = d[NUM].describe().round(2); print(desc)
q1, q3 = d.n_chars.quantile([.25, .75]); lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
print(f"IQR n_chars: Q1={q1} Q3={q3} IQR={q3-q1} bounds {lo} to {hi}; outside: {int(((d.n_chars<lo)|(d.n_chars>hi)).sum())}")
f, a = plt.subplots(2, 3, figsize=(12, 6))
for x, c in zip(a.flat, NUM): x.hist(d[c], bins=25, color=BLUE); x.set_title(c)
a.flat[5].axis("off"); savefig("2_2_histograms.png")
f, a = plt.subplots(figsize=(9, 4)); sns.boxplot(data=d, x="n_chars", y="label", order=LABELS, color=BLUE, ax=a); a.set(xlabel="Characters", ylabel=""); savefig("2_2_boxplots.png")
f, a = plt.subplots(figsize=(8, 3.5)); s = d.opening.value_counts()[::-1]; a.barh(s.index, s.values, color=BLUE); a.set_xlabel("Training messages"); savefig("2_2_bar_opening.png")
f, a = plt.subplots(figsize=(8, 3.5)); s = d.label.value_counts().reindex(LABELS)[::-1]; b = a.barh(s.index, s.values, color=BLUE); a.bar_label(b, padding=3); a.set_xlabel("Training messages"); savefig("2_3_balance.png")
f, a = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey=True)
for x, l in zip(a.flat, LABELS): x.scatter(d.n_words, d.n_digits, s=12, color=GREY); m = d[d.label == l]; x.scatter(m.n_words, m.n_digits, s=14, color=BLUE); x.set_title(l)
f.supxlabel("Words"); f.supylabel("Digits"); savefig("2_3_scatter.png")
f, a = plt.subplots(figsize=(6, 5)); corr = d[NUM].corr(); sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=a); savefig("2_3_heatmap.png")
sns.pairplot(d[["n_words", "n_question", "caps_share", "n_digits"]], corner=True, plot_kws=dict(s=10, color=BLUE), diag_kws=dict(color=BLUE)).savefig(OUT / "2_3_pairplot.png", dpi=110); plt.close("all")
med = d.groupby("label").n_words.median().reindex(LABELS); ids = d.text.str.contains(r"tp-\d{6}", case=False).groupby(d.label).mean().reindex(LABELS)
print("median words\n", med, "\nshare with an order number\n", ids.round(3))
save("task2", dict(missing=0 if not d.isna().any().any() else 1, describe=desc.to_dict(), iqr=dict(q1=q1, q3=q3, lo=lo, hi=hi, outside=int(((d.n_chars < lo) | (d.n_chars > hi)).sum())),
     median_words=med.to_dict(), order_id_share=ids.to_dict(), corr_chars_words=corr.loc["n_chars", "n_words"]))
