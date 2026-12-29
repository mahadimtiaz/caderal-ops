# Roll number: [roll number]   Date: 2026-12-29   (written with help from Claude, an AI assistant)
"""Shared settings: seeds, paths, features, the pipeline, plots and the experiment log."""
import csv, json, os, random, re, sys, time, warnings
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3"); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
random.seed(SEED); np.random.seed(SEED)
QUICK = "--quick" in sys.argv
ROOT = Path(__file__).resolve().parent.parent
DATA, MODELS = ROOT / "data", ROOT / "models"
OUT = ROOT / ("results_quick" if QUICK else "results"); OUT.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
LABELS = ["order_tracking", "order_action", "product_question", "policy_question", "escalation", "chit_chat"]
NUM = ["n_chars", "n_words", "n_question", "caps_share", "n_digits"]
CAT = ["opening"]
BLUE, GREY = "#2a78d6", "#b9c3ce"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 11})


def norm(t): return t.lower().strip(" ?.!")


def opening(t):
    w = (re.findall(r"[a-z']+", t.lower()) or [""])[0]
    if w in {"hi", "hello", "hey", "hiya", "good", "morning", "thanks", "thank", "cheers"}: return "greeting"
    if w in {"what", "what's", "whats", "how", "when", "where", "which", "who", "why"}: return "question word"
    if w in {"is", "are", "do", "does", "did", "can", "could", "has", "have", "will"}: return "yes/no question"
    if w in {"i", "i'm", "i'd", "i'll", "my", "im"}: return "first person"
    return "other"


def add_features(df):
    d = df.copy(); t = d["text"]
    d["n_chars"] = t.str.len().astype(float)
    d["n_words"] = t.str.split().str.len().astype(float)
    d["n_question"] = t.str.count(r"\?").astype(float)
    d["caps_share"] = t.map(lambda s: sum(c.isupper() for c in s) / max(1, len(s)))
    d["n_digits"] = t.str.count(r"\d").astype(float)
    d["opening"] = t.map(opening)
    return d


def load(name): return add_features(pd.read_csv(DATA / f"{name}.csv", keep_default_na=False))


def prep(num=NUM, cat=CAT, ngram=(1, 2), text=True):
    parts = []
    if text: parts.append(("text", TfidfVectorizer(ngram_range=ngram, sublinear_tf=True), "text"))
    if num: parts.append(("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), list(num)))
    if cat: parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), list(cat)))
    return ColumnTransformer(parts)


def pipeline(C=1.0, **kw):
    return Pipeline([("prep", prep(**kw)), ("model", LogisticRegression(C=C, max_iter=3000, random_state=SEED))])


def cv5(): return StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)


def scores(y, p): return {"accuracy": float(accuracy_score(y, p)), "macro_f1": float(f1_score(y, p, average="macro"))}


def savefig(name): plt.tight_layout(); plt.savefig(OUT / name, dpi=150); plt.close("all"); print("  figure:", name)


def save(task, d): (OUT / f"{task}.json").write_text(json.dumps(d, indent=1, default=float))


def log(step, model, settings, split, metric, score, notes=""):
    """Add a row to experiment_log.csv; a rerun of the same experiment replaces its old row."""
    print(f"  [{step}] {model} | {settings} | {split} {metric} = {score:.4f}")
    if QUICK: return
    lock = open(OUT / ".lock", "w")
    try: import fcntl; fcntl.flock(lock, fcntl.LOCK_EX)          # safe if two steps run together
    except ImportError: pass
    f = ROOT / "experiment_log.csv"; rows = list(csv.reader(f.open(encoding="utf-8")))
    key = [str(step), model, settings, split, metric]
    rows = [r for r in rows if [r[0], r[2], r[3], r[4], r[5]] != key]
    rows.append([str(step), time.strftime("%Y-%m-%d"), model, settings, split, metric, f"{score:.4f}", notes])
    with f.open("w", newline="", encoding="utf-8") as h: csv.writer(h, lineterminator="\n").writerows(rows)
    lock.close()
