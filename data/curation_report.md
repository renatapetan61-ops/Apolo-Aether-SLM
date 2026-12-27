# Dataset curation report — initial pass

Checked: 2026-12-27  
Discovery: Hugging Face Hub metadata and dataset cards, with Firecrawl page retrieval.

## Initial shortlist

| Dataset | Role | Declared license | Decision |
|---|---|---|---|
| [SemFence PT-BR Sentences](https://huggingface.co/datasets/semfence/ptbr-sentences) | Small Brazilian Portuguese seed / speech text | CC BY 4.0 compilation; row-level sources include CC0-1.0 and CC BY 4.0 | Candidate; filter by `source_license`, preserve `source_url` and attribution |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | English text pretraining | ODC-By 1.0; Common Crawl Terms also apply | Hold; underlying web-page rights need review; 5.84 TB is far too large for initial download |
| [CodeFeedback-Filtered-Instruction](https://huggingface.co/datasets/m-a-p/CodeFeedback-Filtered-Instruction) | Code instruction fine-tuning | Apache 2.0 declared | Candidate; audit record-level provenance, secrets, personal data, code safety and quality |
| [IFM Code-Reasoning](https://huggingface.co/datasets/IFM/Code-Reasoning) | Code reasoning | Apache 2.0 declared | Hold; approximately 3.28 TB, select a subset only after review |
| [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) | Python evaluation | CC BY 4.0 declared | Evaluation only; do not train on benchmark examples |
| [Cohere xP3x](https://huggingface.co/datasets/CohereLabs/xP3x) | Multilingual instruction tasks incl. Portuguese | Apache 2.0 declared for collection | Hold; card warns individual source datasets can have different licenses; approx. 922 GB |
| [Corpus Carolina](https://huggingface.co/datasets/carolina-c4ai/corpus-carolina) | Brazilian Portuguese corpus | Mixed source licenses; CC BY 4.0 covers headers | Excluded pending source-level license filtering |

## Important findings

- The Hugging Face metadata for Corpus Carolina displays CC BY 4.0, but the dataset card explains that the source texts have multiple licenses and that CC BY 4.0 covers the Carolina headers. Treating every source text as CC BY would be incorrect.
- FineWeb-Edu declares ODC-By 1.0 and explicitly points to Common Crawl Terms. That database license is not treated as blanket permission for every underlying page.
- Cohere xP3x declares Apache 2.0 for the collection but explicitly notes that individual datasets may carry different licenses.
- The Portuguese seed dataset is small (about 10.7k rows). Its rows expose `source_license` and `source_url`; ingestion must filter and preserve these fields.
- CodeFeedback contains about 157k rows and fields `query`, `answer`, `resource`, and `lang`. Its declared Apache 2.0 license is a useful starting point, not a replacement for record-level safety and provenance review.

## Current decision

No raw data has been downloaded and no dataset has been approved for model training yet. The next engineering task is to implement a provenance-preserving importer that:
1. reads only allowlisted datasets and pinned revisions;
2. filters by source-level license where available;
3. records hashes, source URLs, and attribution;
4. removes duplicates, secrets, personal data and unsafe code;
5. produces a reviewed dataset manifest before training.

Do not run full-corpus downloads on GitHub-hosted Actions. Use streaming and small, explicit subsets; store resulting data in suitable external storage, not Git history.
