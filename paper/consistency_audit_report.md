# Manuscript Consistency Audit Report (npj Digital Medicine Final Lock)

**Overall Status:** PASS

## 1. Word-Count Limits
| Section | Words | Limit | Status |
| :--- | :---: | :---: | :---: |
| Title | 11 | ≤ 18 | PASS |
| Abstract | 142 | ≤ 150 | PASS |
| Main Text (Intro + Results + Discussion) | 3080 | 2,400–3,600 | PASS |
| — Introduction | 248 | — | — |
| — Results | 2379 | — | — |
| — Discussion | 453 | — | — |

## 2. Automated Numeric & Table Verification (`paper_stats_verified.json`)
- **Checks evaluated (Main + Supplement + TeX CIs):** 239 (71 main + 140 suppl + 28 tex)
- **Numeric mismatches (`manuscript.md`):** 0
- **Numeric mismatches (`manuscript.tex`):** 0
- **Numeric mismatches (`supplementary.tex`):** 0
- **Structural assertions failed:** 0 

## 3. Hygiene, Citations, Figures & PDFs
- **Unescaped `%` in TeX:** 0
- **Pending placeholders:** {'manuscript.md': 0, 'manuscript.tex': 0}
- **Forbidden tokens (`manuscript.tex` / `.md`):** [] / []
- **Missing / unused BibTeX keys:** [] / []
- **All 4 figures present (PDF+PNG):** PASS
- **Compiled PDFs verified (`pypdf`):** PASS
- **Frozen weights & cache untouched:** PASS
