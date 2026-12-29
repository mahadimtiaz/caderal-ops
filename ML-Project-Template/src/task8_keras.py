# Roll number: [roll number]   Date: 2026-12-29   (written with help from Claude, an AI assistant)
"""Steps 8.1 and 8.2: Keras network, then dropout and learning rates. TensorBoard logs go to results/tensorboard."""
from common import *
import tensorflow as tf
tf.keras.utils.set_random_seed(SEED); tf.config.threading.set_intra_op_parallelism_threads(4)
tr, va = load("train"), load("validation"); P = prep().fit(tr); X, V = [np.asarray(P.transform(d).todense(), "float32") for d in (tr, va)]; y, w = [np.array([LABELS.index(l) for l in d.label]) for d in (tr, va)]; E = 5 if QUICK else 40; r = {"inputs": X.shape[1]}


def run(drop, lr, tb=False):
    tf.keras.utils.set_random_seed(SEED); k = tf.keras; m = k.Sequential([k.Input((X.shape[1],)), k.layers.Dense(64, activation="relu"), k.layers.Dropout(drop), k.layers.Dense(32, activation="relu"), k.layers.Dropout(drop), k.layers.Dense(6, activation="softmax")]); m.compile(k.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    h = m.fit(X, y, validation_data=(V, w), epochs=E, batch_size=32, verbose=0, callbacks=[k.callbacks.TensorBoard(str(OUT / "tensorboard"))] if tb else []).history
    return m, h, scores(w, m.predict(V, verbose=0).argmax(1))


m, h, s = run(0.0, 1e-3, True); r["params"] = m.count_params(); r["base"] = s; r["hist"] = h; m.summary()
for k, v in s.items(): log("8.1", "Keras network 64-32", "dropout 0, lr 0.001", "validation", k, v)
f, a = plt.subplots(1, 2, figsize=(11, 3.8))
for x, k in zip(a, ("loss", "accuracy")): x.plot(h[k], color=GREY, lw=2, label="training"); x.plot(h["val_" + k], color=BLUE, lw=2, label="validation"); x.set(xlabel="Epoch", ylabel=k); x.legend(frameon=False)
savefig("8_1_keras_curves.png"); r["sweep"] = []; f, a = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for x, sets in zip(a, ([(0.0, 1e-3), (.3, 1e-3), (.5, 1e-3)], [(.3, 1e-4), (.3, 1e-3), (.3, 1e-2)])):
    for (dr, lr), c in zip(sets, ("#9ec5f4", BLUE, "#104281")):
        _, h, s = run(dr, lr); r["sweep"].append(dict(dropout=dr, lr=lr, val_loss_min=min(h["val_loss"]), val_loss_end=h["val_loss"][-1], **s)); x.plot(h["val_loss"], color=c, lw=2, label=f"dropout {dr}, lr {lr}"); log("8.2", "Keras network 64-32", f"dropout {dr}, lr {lr}", "validation", "macro_f1", s["macro_f1"])
    x.set(xlabel="Epoch", ylabel="Validation loss"); x.legend(frameon=False)
savefig("8_2_dropout_lr.png"); save("task8_keras", r)
