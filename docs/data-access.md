# Data access

## Source

The Turkish source dataset is a custom extraction of the Manifesto Corpus, release 2026-1 (57,238 rows). The source CSV is not included in this repository.

SHA-256 of the source CSV:

```text
6a2b7446ae007da8fce4a0639ae5de9a58c2fa43e44889b8ad1d9e60666d24a7
```

## Candidate retrieval

Initial retrieval for June and November 2015 and June 2018:

```bash
python scripts/data/retrieve_candidate_pairs.py /path/to/turkish_corpus.csv /path/to/candidates.csv
```

Supplementary retrieval for June 2011:

```bash
python scripts/data/retrieve_2011.py /path/to/turkish_corpus.csv /path/to/output_directory
```

## Provenance

`data/metadata/tr_candidate_provenance_v09.csv` contains candidate identifiers, category assignments, source identifiers, raw and parent Manifesto codes, mapping bases and review decisions. It excludes source excerpts and item text. The provenance export can be regenerated from the full v09 working master:

```bash
python scripts/data/export_provenance.py /path/to/review_master_v09.csv data/metadata/tr_candidate_provenance_v09.csv
```
