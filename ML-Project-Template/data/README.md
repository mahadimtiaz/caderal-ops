# data

| File | Rows | Contents |
|---|---|---|
| `train.csv` | 754 | Training split |
| `validation.csv` | 162 | Validation split |
| `test.csv` | 149 | Sealed test split |
| `handwritten.csv` | 120 | Second test: hand-written messages |
| `train.jsonl`, `val.jsonl`, `test.jsonl` | 1,080, 120, 120 | Original files from the caderal-ops project |
| `raw/` | | Fashion-MNIST and ResNet18 downloads, not in Git |

The split is 71/15/14. Whole sentence templates stay in one file, so an exact 70/15/15 was not possible.

Test file SHA-256 (Step 3.1): `a5352615905c5f38c021f93c61c853178bc82d9cf0a1c730b17ad0603f3e2ceb`

Hand-written file SHA-256: `03b0fded006404211729067a873f571f4eef580a2520c8a84f0a45bb42d2310a`

The full test was scored on 29 December 2026, after the settings were fixed. Quick mode scores the same file again with a smaller model. Do not use those scores to choose settings.
