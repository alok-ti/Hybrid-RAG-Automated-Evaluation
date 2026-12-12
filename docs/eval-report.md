# Retrieval A/B evaluation report

No live schema-2 benchmark JSON has been saved in `evals/results/` yet. This document intentionally contains no retrieval or latency values. Do not copy numbers from unit tests, a synthetic fixture, or an unreviewed dataset into this report.

After a real Qdrant/model benchmark creates `evals/results/phase3-ab.json`, render the Markdown from that saved JSON only:

```bash
make eval-render
# or
python scripts/render_eval_report.py \
  --json evals/results/phase3-ab.json \
  --output docs/eval-report.md
```

The JSON report includes the dataset version and SHA-256, pinned fixture commit, code SHA/Git revision, runtime hardware metadata, fixed search configuration, per-question rows, aggregates, and measured latency percentiles. The renderer refuses missing provenance and does not rerun retrieval. The 50 dataset questions remain `reviewed: false`; a valid benchmark report is not evidence that gold labels were human-verified.
