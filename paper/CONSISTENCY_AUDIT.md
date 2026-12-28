# Manuscript Consistency Audit Report (Nature Communications Ph1+Ph2)

**Overall Status:** PASS

## 1. Word-Count Limits
| Section | Words | Limit | Status |
| :--- | :---: | :---: | :---: |
| Title | 12 | ≤ 18 | PASS |
| Abstract | 150 | ≤ 150 | PASS |
| Main Text (Intro + Results + Discussion) | 3987 | ≤ 4,000 | PASS |
| — Introduction | 302 | — | — |
| — Results | 3241 | — | — |
| — Discussion | 444 | — | — |

## 2. Automated Numeric & Table Verification (`paper_stats_verified.json`)
- **Checks evaluated (Main + Supplement):** 237 (148 main + 75 supplement)
- **Numeric mismatches (`manuscript.md`):** 0
- **Numeric mismatches (`manuscript.tex`):** 0
- **Numeric mismatches (`supplementary.tex`):** 0
- **Structural assertions failed:** 0 

## 3. LaTeX Safety & Prose Hygiene
- Unescaped `%` lines (`manuscript.tex` & `supplementary.tex`): 0 PASS
- Pending markers (`md/tex`): 0/0 PASS
- Code/dropped-module leaks (`tex/md`): 0/0 

## 4. BibTeX Citation Integrity
- Unique `\cite{}` keys: 35 | `references.bib` entries: 35 | Missing: 0 | Unused: 0 

## 5. Publication Figures, PDF & Frozen Artifacts
- All 4 PDF+PNG figure pairs present: PASS
- `manuscript.pdf` & `supplementary.pdf`: PASS
- PDF text extraction check: PASS
- Frozen weights present: PASS
- Study caches (`flash` / `lite`): 120/120, 120/120 (PASS)
