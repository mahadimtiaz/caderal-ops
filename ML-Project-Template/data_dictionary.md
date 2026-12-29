# Data dictionary

**Dataset:** Thistle & Pine customer intent dataset, https://github.com/mahadimtiaz/caderal-ops/tree/main/finetune/data  **Rows:** 1,320  **Columns:** 2  **Target:** `label`

| Column | Type | Unit | Allowed values | Source | Meaning |
|---|---|---|---|---|---|
| `text` | Text | None (2 to 123 characters) | Any non-empty message | Train and validation: templates in `make_dataset.py`. Test: hand-written | The customer's message |
| `label` | Category | None | `order_tracking`, `order_action`, `product_question`, `policy_question`, `escalation`, `chit_chat` | Train and validation: label of the template. Test: labelled by hand | The intent, which decides the agent that handles the message |

These columns were added by the scripts:

| Column | Type | Unit | Allowed values | Source | Meaning |
|---|---|---|---|---|---|
| `template` | Text | None | Label and number | `task1_data.py` | Sentence template the message was made from; used only for splitting |
| `n_chars` | Number | Characters | 1 or more | `common.py` | Message length |
| `n_words` | Number | Words | 1 or more | `common.py` | Message length |
| `n_question` | Number | Count | 0 or more | `common.py` | Question marks |
| `caps_share` | Number | Share | 0 to 1 | `common.py` | Share of characters that are capitals |
| `n_digits` | Number | Count | 0 or more | `common.py` | Digits |
| `opening` | Category | None | greeting, question word, yes/no question, first person, other | `common.py` | Type of the first word |

## Meaning of each label

| Label | Meaning | Train | Validation | Test | Hand-written |
|---|---|---|---|---|---|
| `order_tracking` | Where is my order, or its delivery status | 139 | 26 | 25 | 20 |
| `order_action` | Refund, return, cancel, replace or change my order | 139 | 30 | 27 | 20 |
| `product_question` | Features, care, size, stock or price of a product | 136 | 27 | 30 | 20 |
| `policy_question` | General shop rules: delivery cost, returns, payment, discounts | 108 | 23 | 19 | 20 |
| `escalation` | Anger, legal or chargeback threat, injury, safety, or asking for a person | 122 | 35 | 24 | 20 |
| `chit_chat` | Greetings, thanks or off-topic | 110 | 21 | 24 | 20 |
| **Total** | | **754** | **162** | **149** | **120** |

## Quality checks
- Missing or empty values: none.
- Exact duplicates: none.
- Repeats when capital letters and end punctuation are ignored: 135 of the 1,200 generated messages, removed.
- Hand-written messages that also appear in the generated data: none.
