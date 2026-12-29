# Roll number: [roll number]   Date: 2026-12-29   (written with help from Claude, an AI assistant)
"""Steps 1.5, 1.6, 3.1: rebuild the template id of each message, remove duplicates, split 70/15/15 BY TEMPLATE, seal the test set."""
from common import *
import hashlib
import project_make_dataset as g

random.seed(7)                                   # the project's own seed: repeat its generator and keep the template number
rows = []
for label, temps in g.T.items():
    seen, tries = set(), 0
    while len(seen) < 200 and tries < 5000:
        tries += 1; tpl = random.choice(temps); text = g.noisy(g.fill(tpl))
        if text in seen: continue
        seen.add(text); rows.append((text, label, f"{label}:{temps.index(tpl)}"))
rebuilt = pd.DataFrame(rows, columns=["text", "label", "template"])
rd = lambda n: pd.DataFrame([json.loads(l) for l in (DATA / f"{n}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])
orig = pd.concat([rd("train"), rd("val")])
assert sorted(zip(orig.text, orig.label)) == sorted(zip(rebuilt.text, rebuilt.label)), "rebuilt data differs from the project's files"
print("rebuilt all", len(rebuilt), "generated messages exactly; templates:", rebuilt.template.nunique())
key = rebuilt.text.map(norm); dup = int(key.duplicated().sum())
conflict = int((rebuilt.assign(k=key).groupby("k").label.nunique() > 1).sum())
df = rebuilt[~key.duplicated()].reset_index(drop=True)
print("exact duplicates:", int(rebuilt.text.duplicated().sum()), "| duplicates ignoring case and end punctuation:", dup, "| conflicting labels:", conflict, "| left:", len(df))
rng = np.random.RandomState(SEED); part = {}
for lab in LABELS:                               # fill test, then validation, then train, with whole templates
    s = df[df.label == lab].template.value_counts(); t = list(rng.permutation(sorted(s.index))); n = s.sum()
    for name in ("test", "validation"):
        got = 0
        while got + s[t[0]] / 2 < .15 * n: got += s[t[0]]; part[t.pop(0)] = name
    for x in t: part[x] = "train"
df["split"] = df.template.map(part); info = {}
for name in ("train", "validation", "test"):
    d = df[df.split == name].drop(columns="split").sample(frac=1, random_state=SEED); d.to_csv(DATA / f"{name}.csv", index=False)
    info[name] = {"rows": len(d), "share": len(d) / len(df), "templates": d.template.nunique(), "classes": d.label.value_counts().reindex(LABELS).to_dict()}
    print(name, info[name])
h = rd("test"); h["template"] = [f"hand:{i}" for i in range(len(h))]; h.to_csv(DATA / "handwritten.csv", index=False)
overlap = len(set(h.text.map(norm)) & set(df.text.map(norm)))
sha = {n: hashlib.sha256((DATA / f"{n}.csv").read_bytes()).hexdigest() for n in ("test", "handwritten")}
print("test SHA-256:", sha["test"]); print("handwritten SHA-256:", sha["handwritten"], "| overlap:", overlap)
save("task1", dict(generated=len(rebuilt), duplicates=dup, conflicts=conflict, clean=len(df), split=info, sha=sha, handwritten=len(h), overlap=overlap))
