# Citation audit

| key | result | source |
|---|---|---|
| dobler-de-melo-2023-focus | OK | crossref title search |
| goyal-etal-2022-flores | CHECK: title: bib "The {F}lores-101 Evaluation Benchmark for Low-Resource and Multilingual Machine Translation" vs source "The <scp>Flores-101</scp> Evaluation Benchmark for Low-Resource and Multilingual Machine Translation" | crossref title search |
| hewitt-liang-2019-designing | OK | crossref title search |
| hu-etal-2022-lora | CHECK: title: bib "{LoRA}: Low-Rank Adaptation of Large Language Models" vs source "ID-LoRA: Intrinsic Dimension-Based Pruning with Low-Rank Adaptation for Vision-Language Models"; year: bib 2022 vs source 2025; first author: bib "hu" vs source "liang" | crossref title search |
| meng-etal-2019-glyce | CHECK: title: bib "Glyce: Glyph-vectors for Chinese Character Representations" vs source "A Structure Character Modeling for Chinese Character Glyph Description"; year: bib 2019 vs source 2009; first author: bib "meng" vs source "wu" | crossref title search |
| minixhofer-etal-2022-wechsel | OK | crossref title search |
| minixhofer-etal-2024-zero | OK | crossref title search |
| ravfogel-etal-2020-null | OK | crossref title search |
| rei-etal-2022-comet | OK | crossref title search |
| si-etal-2023-sub | OK | crossref title search |
| sun-etal-2014-radical | OK | crossref title search |
| tiedemann-thottingal-2020-opus | CHECK: title: bib "{OPUS}-{MT} -- Building open translation services for the World" vs source "The OPUS-MT Dashboard – A Toolkit for a Systematic Evaluation of Open Machine Translation Models"; year: bib 2020 vs source 2023 | crossref title search |

## Resolution (2026-10-17)
- All 38 cited entries were verified against an authoritative record. Methods: ACL Anthology .bib (19), the arXiv API (9), Crossref (10, re-run with backoff after HTTP 429).
- Remaining automatic flags, checked by hand, are all fine:
  - **WMT24++:** "&" vs "\&" only.
  - **Flores-101:** Crossref title has `<scp>` markup.
  - **Fan et al. 2021 (M2M-100):** the Crossref search returned a different paper. Verified on jmlr.org: JMLR 22(107):1–48.
  - **LoRA, Glyce:** the Crossref search returned different papers. Titles verified via the arXiv API (2106.09685, 1901.10125); venues are ICLR 2022 and NeurIPS 2019.
  - **OPUS-MT:** verified via Anthology 2020.eamt-1.61.
  - **Hewitt 2021:** a web page; the URL resolves (HTTP 200).
- Open: WMT24++ and MADLAD-400 are cited as arXiv preprints; published venues are not checked (DBLP unreachable from the cluster).
