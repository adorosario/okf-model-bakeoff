# The 16-document corpus: sources and licences

This file is at the repository root, not inside `bench/dataset/`, on purpose. The
published provenance anchor for the corpus is the git tree hash of `bench/dataset`
(`323cc843…`), which is what the benchmark runs actually read. Adding a file inside
that directory would change the hash and break a claim the dashboard makes. So the
documentation lives out here and the measured tree stays frozen.

**Do not take the summary below as legal advice.** It is a good-faith statement of
where each document came from and what its terms appear to be.

---

## Provenance

`payload.json` carries the extracted text the benchmark reads, plus a `sha256` of the
source artefact. Six fixtures also commit the raw download.

| # | doc_id | Origin | Terms |
|---|---|---|---|
| 1 | `adversarial_minimal_globex` | **Written for this benchmark** | Apache-2.0, with this repo |
| 2 | `blog_rag_vs_finetuning` | **Written for this benchmark** | Apache-2.0, with this repo |
| 3 | `contract_msa_acme_globex` | **Written for this benchmark** (fictional Acme/Globex) | Apache-2.0, with this repo |
| 4 | `faq_billing` | **Written for this benchmark** | Apache-2.0, with this repo |
| 5 | `readme_vector_lib` | **Written for this benchmark** (fictional `vectorlite`) | Apache-2.0, with this repo |
| 6 | `support_ticket_001_login_reset` | **Written for this benchmark** | Apache-2.0, with this repo |
| 7 | `support_ticket_002_bulk_import_stuck` | **Written for this benchmark** | Apache-2.0, with this repo |
| 8 | `support_ticket_003_webhook_secret` | **Written for this benchmark** | Apache-2.0, with this repo |
| 9 | `hearing_ai_game_changers_2018` | US House Oversight IT Subcommittee hearing, 14 Feb 2018, Serial 115-57. [govinfo.gov](https://www.govinfo.gov/content/pkg/CHRG-115hhrg30296/html/CHRG-115hhrg30296.htm) | **US Government work — public domain** (17 U.S.C. §105) |
| 10 | `nac_science_committee_minutes_2024` | NASA Advisory Council Science Committee meeting report, 25 Mar 2024. [science.nasa.gov](https://science.nasa.gov/wp-content/uploads/2024/09/nac-science-committee-meeting-minutes-march-2024-signed-tagged.pdf) | **US Government work — public domain** |
| 11 | `nist_csf_2_intro` | NIST Cybersecurity Framework 2.0 landing page, nist.gov | **US Government work — public domain** |
| 12 | `gutenberg_alice_excerpt` | *Alice's Adventures in Wonderland*, Lewis Carroll (1865), via Project Gutenberg | Underlying work is **public domain**. The committed HTML retains the Project Gutenberg header, which carries the PG Licence and trademark terms |
| 13 | `wikipedia_rag` | Wikipedia, "Retrieval-augmented generation" | **CC BY-SA 4.0** — see Attribution below |
| 14 | `wikipedia_table_of_contents_layout` | Wikipedia, "Mergers and acquisitions" | **CC BY-SA 4.0** — see Attribution below |
| 15 | `arxiv_attention_is_all_you_need` | Vaswani et al., *Attention Is All You Need*, [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) | **arXiv default licence** — see Open question below |
| 16 | `arxiv_layoutlm_v3` | Huang et al., *LayoutLMv3*, [arXiv:2204.08387](https://arxiv.org/abs/2204.08387) | **arXiv default licence** — see Open question below |

Eleven of the sixteen are unambiguously redistributable: eight written here, three US
Government works.

## Attribution — CC BY-SA 4.0 material

Documents 13 and 14 are Wikipedia articles, licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) by their contributors.
Author histories: [Retrieval-augmented generation](https://en.wikipedia.org/w/index.php?title=Retrieval-augmented_generation&action=history)
and [Mergers and acquisitions](https://en.wikipedia.org/w/index.php?title=Mergers_and_acquisitions&action=history).

**Those two files are CC BY-SA 4.0, not Apache-2.0.** Share-alike travels with them.
The repository's Apache-2.0 licence covers the code and the fixtures written here; it
does not and cannot relicense third-party material.

## Open question — the two arXiv papers

Neither paper carries a Creative Commons notice, so both are under arXiv's default
*perpetual, non-exclusive licence to distribute*. That grants **arXiv** the right to
distribute. It is not a general grant to third parties.

This repository currently commits both PDFs and their extracted text. Redistributing
arXiv papers inside an ML benchmark corpus is common practice, and the use here is
non-commercial benchmark input with full citation — but "common" is not the same as
"licensed", and this note exists so nobody has to guess what was decided.

If you want the exposure gone, the options are:

1. Remove the two PDFs and keep the extracted text (smaller surface, same text).
2. Remove both fixtures and re-run the affected arms (changes the corpus, changes
   every published number).
3. Contact the authors for explicit permission.

Option 1 changes the `bench/dataset` tree hash and therefore the published provenance
anchor, so it needs the anchor restated at the same time. Option 2 needs a full re-run.
**Neither has been done. The papers are here as downloaded.**

## What the dashboard claims

The dashboard does **not** claim the corpus is public domain, because it is not. It
says the corpus is public and points here. An earlier draft of this work did make a
blanket public-domain claim; it was wrong, and this file is the correction.
