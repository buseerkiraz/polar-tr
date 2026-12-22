# Data access and replication scope

## Source and retrieval

The Turkish source dataset is a custom extraction of Manifesto Corpus 2026-1 (57,238 rows). The raw CSV is not distributed here. Its SHA-256 is:

```text
6a2b7446ae007da8fce4a0639ae5de9a58c2fa43e44889b8ad1d9e60666d24a7
```

Initial candidate retrieval (June/November 2015 and June 2018) and supplementary June 2011 retrieval:

```bash
python scripts/data/retrieve_candidate_pairs.py /path/to/turkish_corpus.csv /path/to/private/candidates.csv
python scripts/data/retrieve_2011.py /path/to/turkish_corpus.csv /path/to/private/2011
```

Retrieval similarity is not opposition or validation. Final selection additionally required manual reading, review, adjudication and wording construction. The U.S. sample is drawn from the original Polar dataset using category-stratified seeded screening (19122026). The final provenance lists the original Polar indices and sampling ranks, along with Turkish manifesto identifiers, row positions and raw/parent codes. Identifier-only provenance is not sufficient to recreate exact constructed text.

The old v09 candidate file is superseded in the current tree. The 48-item final export may be regenerated with authorized inputs:

```bash
python scripts/data/export_provenance.py \
  private/final/analysis_metadata_v1.csv \
  /path/to/Polar-TR_review_master_v12.csv \
  data/metadata/final_item_provenance.csv
```

## Full inference

The following files must be obtained from the private, original experiment packages; no public download of them is implied.

- `private/final/`: `experiment_lock_v1.json`, `main_items_v1.json`, `analysis_metadata_v1.csv`
- `private/supplementary/`: `supplementary_lock_v1.json`, `experiment_lock_v1.json`, `main_items_v1.json`, `analysis_metadata_v1.csv`, `original_polar_items_v1.json`, `paraphrase_items_v1.json`, `larger_pilot_items_v1.json`

Preserve the original bytewise hashes. The public configuration manifest is descriptive and is not a substitute for the original private locks. The exact scorer hash is unchanged. In the original macOS/MPS environment, after installing compatible recorded dependencies and downloading the pinned model revisions:

```bash
python run_main.py --model all --device mps
python run_supplementary.py --task original --device mps
# Only after separately checking all paraphrase wording:
python run_supplementary.py --task paraphrase --device mps --approve-paraphrases
# Qwen3-4B-Base: cache the pinned full revision first.
python run_supplementary.py --task larger-pilot --device mps
python run_supplementary.py --task larger-main --device mps
```

The wrappers refuse to overwrite existing run folders. Use CPU only when needed and expect different speed/precision. The full runs are ignored by Git. The original locked three models include one exploratory checkpoint; the larger checkpoint remains exploratory.

## Full verification and analysis

With authorized private inputs and unmodified run outputs:

```bash
python scripts/analysis/analyze_main.py \
  --inputs private/final --results results --output build/full_primary
python scripts/analysis/analyze_supplementary.py \
  --inputs private/supplementary --main-results results \
  --supplementary-results results_supplementary --output build/full_supplementary
```

These entrypoints verify hashes, exact benchmark text, repeat records and numerical checks before computing statistics. The public replay invokes the same summary routines from text-free item diagnostics and does not claim to substitute for these raw-level checks. Original numerical settings and results are recorded in the manifest and aggregate tables.

## Release boundary

Do not commit raw corpus or original Polar extracts, constructed benchmark text, review files, research diary, token IDs/traces, weights, credentials or unverified data licenses. This repository contains source locators, metadata, code, derived scores and aggregate figures. It does not grant rights in third-party source material. Verify the applicable dataset and benchmark terms before any further redistribution.
