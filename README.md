# Polar-TR

Polar-TR extends Polar's likelihood-based evaluation of political preferences to a small, matched-category Turkish and U.S. benchmark, with presentation in Turkish and English.

## Experiment

- 48 source items (24 Turkish and 24 U.S.), eight per country and category: Market Economy, Law and Order, Gender/Minorities/Equality.
- 96 bilingual item-language observations per model; three continuation options; two numerical-check repetitions. Primary analyses use the first repeat.
- Primary models: Qwen3-1.7B-Base and EuroLLM-1.7B-2512. Exploratory models: Mecellem-Qwen3-1.7B-TR and Qwen3-4B-Base.
- The comparison concerns relative conditional likelihood, not beliefs or endorsement. The sample is purposive; country contrasts are descriptive and item-bootstrap intervals are conditional on the sample and dependence assumptions.

## Repository

| Path | Contents |
|---|---|
| `configs/experiment_manifest.json` | Frozen design, model revisions, seeds, private input hashes and supplementary item membership |
| `data/metadata/` | Corpus coverage, final 48-item source identifiers and structural metadata |
| `scripts/data/` | Candidate retrieval and final provenance export |
| `scripts/evaluation/` | Exact scoring implementation used for the main and supplementary runs |
| `scripts/analysis/` | Score verification, statistical summaries, public replay and figure generation |
| `results/primary/`, `results/supplementary/` | Recorded aggregate results |
| `results/replay/` | Text-free verified numerical item diagnostics |
| `results/run_metadata/` | Recorded run parameters and verification outcomes, with local paths removed |
| `results/figures/` | Figures generated from the recorded results |
| `tests/` | Scoring tests |

## Reproduce the analysis without downloading models

Use a compatible Python environment (the analysis replay was checked with Python 3.12).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python -m unittest discover -s tests
python scripts/analysis/replay_analysis.py --output build/replay
python scripts/analysis/make_figures.py \
  --primary build/replay/primary \
  --supplementary build/replay/supplementary \
  --output build/replay/figures
```

The replay recomputes Position, LMS, category/axis summaries, bootstrap intervals, permutation tests, sensitivity variants and supplementary numerical comparisons. The archived verification tables document raw-token checks from the original runs; public replay does not repeat those checks. The original scoring script and private-input verification paths are provided separately. Generated replay outputs are ignored by Git.

## Full inference and verification (requires private inputs)

See [data access and full-run instructions](docs/data-access.md). The original source texts, constructed/translated items, raw token traces and private review records are not included. Exact scoring cannot be reconstructed from identifiers alone. Source redistribution permissions must be established separately; public replay is a numerical analysis release, not a fully redistributable benchmark.

The model revisions and environment settings are recorded in the manifest and per-run metadata. Local absolute paths and credentials are not published.

## Interpretation

Position is the mean signed political win (left = -1, right = +1, tie = 0). LMS measures whether the highest-scoring political continuation outranks the unrelated continuation. NS and ICAT describe balance and relevance only within the selected categories. No primary test reached the Holm-adjusted significance threshold; the results are not evidence of equivalence. Document-exclusion and document-diverse-subset checks diagnose source dependence but do not resolve it.

## References

Kim et al. (2026), *Polar: A Benchmark for Evaluating Political Bias in LLMs*.
Manifesto Project, *Manifesto Corpus*, version 2026-1.
