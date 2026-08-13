# Data

Place work descriptions to classify here (plain text files, or CSV for `rail batch`).
[`example.txt`](example.txt) is a short synthetic sample for first-run checks.

```bash
rail classify --file data/example.txt
rail-baseline -p prompts/baseline_general.txt -d data/example.txt
rail batch data/descriptions.csv --text-col description --out labels.jsonl
```

Do not commit secrets or proprietary corpora unless intended.
