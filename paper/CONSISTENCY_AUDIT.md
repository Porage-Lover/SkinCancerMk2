# Manuscript Consistency Audit Report

**Overall Status:** PASS

## 1. Word-Count Limits
| Section | Words | Limit | Status |
| :--- | :---: | :---: | :---: |
| Title | 12 | ≤ 18 | PASS |
| Abstract | 200 | ≤ 200 | PASS |
| Main Text (Intro + Results + Discussion) | 3804 | ≤ 4,000 | PASS |
| — Introduction | 394 | — | — |
| — Results | 2972 | — | — |
| — Discussion | 438 | — | — |

## 2. Automated Numeric Verification (`paper_stats_verified.json`)
- **Checks evaluated:** 293
- **Numeric mismatches (`manuscript.md`):** 0
- **Numeric mismatches (`manuscript.tex`):** 0

## 3. LaTeX Safety & Prose Hygiene
- Unescaped `%` lines in `manuscript.tex`: 0 PASS
- Pending markers (`md/tex/checklists`): 0/0/0 PASS
- Code/enum leaks in main prose: 0 
- Path/thread leaks in Methods (`md/tex`): 0/0 
- Garbled copy-edit typos: 0 

## 4. BibTeX Citation Integrity
- Unique `\cite{}` keys: 26 | `references.bib` entries: 28 | Missing: 0

## 5. Publication Figures, PDF & Frozen Artifacts
- All 4 PDF+PNG figure pairs present: PASS
- `manuscript.pdf`: PASS (366,416 bytes)
- PDF text extraction (CITL signs & headline ACI): PASS
- Frozen weights + retrained MONET MLP present: PASS
- Study caches (`flash` / `lite`): 120/120, 120/120 (PASS)
