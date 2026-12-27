# Manuscript Consistency Audit Report (Option-A V2)

**Overall Status:** PASS

## 1. Word-Count Limits
| Section | Words | Limit | Status |
| :--- | :---: | :---: | :---: |
| Title | 11 | ≤ 18 | PASS |
| Abstract | 149 | ≤ 150 | PASS |
| Main Text (Intro + Results + Discussion) | 3681 | ≤ 4,000 | PASS |
| — Introduction | 305 | — | — |
| — Results | 2747 | — | — |
| — Discussion | 629 | — | — |

## 2. Automated Numeric Verification (`paper_stats_verified.json`)
- **Checks evaluated:** 169
- **Numeric mismatches (`manuscript.md`):** 0
- **Numeric mismatches (`manuscript.tex`):** 0

## 3. LaTeX Safety & Prose Hygiene
- Unescaped `%` lines in `manuscript.tex`: 0 PASS
- Pending markers (`md/tex`): 0/0 PASS
- Code/dropped-module leaks (`tex/md`): 0/0 

## 4. BibTeX Citation Integrity
- Unique `\cite{}` keys: 29 | `references.bib` entries: 29 | Missing: 0 | Unused: 0 

## 5. Publication Figures, PDF & Frozen Artifacts
- All 4 PDF+PNG figure pairs present: PASS
- `manuscript.pdf`: PASS (511,390 bytes)
- PDF text extraction check: PASS
- Frozen weights present: PASS
- Study caches (`flash` / `lite`): 120/120, 120/120 (PASS)
