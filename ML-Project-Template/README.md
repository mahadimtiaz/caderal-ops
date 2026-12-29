# Customer message intent classifier (Thistle & Pine support router)

**Name:** [name]  **Roll number:** [roll number]  **Assigned model:** Logistic regression

## The problem
The model reads one customer message and predicts which of six intents it belongs to: `order_tracking`, `order_action`, `product_question`, `policy_question`, `escalation` or `chit_chat`. The support system of an online homeware shop uses the prediction to decide who handles the message: the Orders agent, the Support agent or the Escalation agent, which hands over to a person. The shop, Thistle & Pine, is fictional.

## Dataset
Messages from the caderal-ops project: 1,320 rows with `text` and `label`.

- **Link:** https://github.com/mahadimtiaz/caderal-ops/tree/main/finetune/data
- **Licence:** the repository has no licence file. [Confirm permission to use it]
- **Where to put it:** the files are already in `data/`. `src/task1_data.py` removes 135 repeated messages and makes the three splits.
- **Images for the CNN:** Fashion-MNIST, downloaded to `data/raw/` on the first run (about 30 MB, plus 45 MB for ResNet18).

## Setup
Python 3.9 on an Intel Mac was used. Other computers may need different TensorFlow and PyTorch versions.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # large download
```

## Full run
```bash
python run_all.py
```
Runs every step and saves figures and scores in `results/`. Allow about 10 minutes on a similar laptop.

## Quick mode
```bash
python run_all.py --quick
```
It took 2 min 39 s here, with the downloads already done. It uses fewer training steps, epochs, images and search settings, and saves to `results_quick/`. Its scores are lower quality and are not added to the log. The recorded results come from the full run.

## Results
Macro-F1, with whole sentence templates kept in one split:

| Model | Validation | Cross-validated | Test |
|---|---|---|---|
| Baseline (most frequent class) | 0.052 | 0.024 | 0.051 |
| Logistic regression, tuned | 0.781 (optimistic: also used for tuning) | 0.690 | 0.683 |
| Neural network (PyTorch) | 0.599 | Not run | 0.635 |

- Test accuracy of logistic regression: 69.1%. On the 120 hand-written messages: 60.0%.
- It found only 33% of the escalations in the test set, so it is not safe to use alone.
- With a random split, cross-validated macro-F1 looks like 0.968 instead of 0.648, because sentence templates leak between folds.
- The caderal-ops project's fine-tuned Qwen2.5-1.5B scored 95.0% on the hand-written messages. That result was not repeated here.

## Folders
| Folder | Contents |
|---|---|
| `data/` | The split files and the original files |
| `notebooks/` | The Colab GPU notebook, and the original project's training notebook |
| `src/` | Scripts, one per task |
| `models/` | Final model and checkpoints |
| `results/` | Figures and scores from the full run |
| `evidence/` | Original screenshots, named by step |

## Sources
- Data, `src/project_make_dataset.py` and `notebooks/router_finetune.ipynb`: https://github.com/mahadimtiaz/caderal-ops
- Fashion-MNIST: https://github.com/zalandoresearch/fashion-mnist
- ResNet18 weights: torchvision
- Libraries: scikit-learn, NumPy, pandas, Matplotlib, seaborn, TensorFlow/Keras, PyTorch
- Claude, an AI assistant, wrote the code, ran the experiments and drafted the report text. [Adjust to your course rules]
