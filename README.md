# Electronics Book Assistant (James M. Fiore Textbooks)

Grounded study assistant for Diploma & B.E. Electronics students built on James M. Fiore's open educational textbooks:
- *DC Electrical Circuit Analysis: A Practical Approach*
- *Semiconductor Devices: Theory and Application, 2E*

Every answer is grounded in retrieved textbook sections with `[Title, PDF p. X]` citations, refuses out-of-scope queries when evidence is missing, and verifies numerical steps with **SymPy**.

## Architecture

![alt text](image.png)

## Setup & Run (Windows PowerShell)

1. Place the two textbook PDFs in `pdfs/` (git-ignored).
2. Create a virtual environment and install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. Configure `.env` from `.env.example` (or set `LLM_PROVIDER=extractive` for offline mode).
4. Extract, chunk, and index:
   ```powershell
   python -m src.ingest --pdf-dir .\pdfs
   python -m src.index_builder
   ```
5. Run the baseline vs. improved retrieval evaluation:
   ```powershell
   python -m eval.run_eval
   ```
6. Launch the Streamlit UI:
   ```powershell
   streamlit run app.py
   ```

## Evaluation Results (Baseline vs. Improved)

Run `python -m eval.run_eval` to populate `eval/eval_results.md` with your measured Top-5 Hit Rates across the 15 questions in `eval/questions.json`:


- Questions evaluated: **15**
- **Vector-Only Top-5 Hit Rate:** 14/15 (**93.3%**)
- **Improved (Hybrid + Rerank) Top-5 Hit Rate:** 15/15 (**100.0%**)

| Method | Top-5 Hits | Total Questions | Top-5 Hit Rate |
|---|---:|---:|---:|
| Vector-Only (BGE + FAISS) | 14 | 15 | 93.3% |
| Hybrid (BM25 + Vector RRF Top-15) -> Rerank Top-5 | 15 | 15 | 100.0% |

## Per-Question Breakdown

| ID | Category | Expected Book & Pages | Vector-Only Top-5 Pages | Vec Hit | Hybrid+Rerank Top-5 Pages | Hyb Hit |
|---|---|---|---|---|---|---|
| Q01 | text | `fiore_dc [13, 25]` | dc:p12, dc:p14, dc:p12, dc:p26, dc:p25 | YES (#5) | dc:p25, dc:p13, dc:p12, dc:p15, semi:p404 | YES (#1) |
| Q02 | table | `fiore_dc [49, 50]` | dc:p48, dc:p56, dc:p70, dc:p48, dc:p55 | NO | dc:p49, dc:p48, dc:p48, dc:p55, dc:p34 | YES (#1) |
| Q03 | table | `fiore_dc [54, 55]` | dc:p55, dc:p54, dc:p54, dc:p71, dc:p56 | YES (#1) | dc:p55, dc:p54, dc:p54, dc:p70, dc:p48 | YES (#1) |
| Q04 | equation | `fiore_dc [82, 83]` | dc:p91, dc:p82, dc:p144, dc:p74, dc:p83 | YES (#2) | dc:p91, dc:p82, dc:p96, dc:p91, dc:p74 | YES (#2) |
| Q05 | equation | `fiore_dc [113, 114]` | dc:p113, dc:p114, dc:p127, dc:p128, dc:p116 | YES (#1) | dc:p113, dc:p127, dc:p114, dc:p122, dc:p139 | YES (#1) |
| Q06 | equation | `fiore_dc [188, 190, 191]` | dc:p191, dc:p188, dc:p190, dc:p188, dc:p198 | YES (#1) | dc:p198, dc:p190, dc:p189, dc:p191, dc:p170 | YES (#2) |
| Q07 | equation | `fiore_dc [192, 194]` | dc:p193, dc:p192, dc:p194, dc:p196, dc:p191 | YES (#2) | dc:p193, dc:p192, dc:p194, dc:p171, semi:p479 | YES (#2) |
| Q08 | text | `fiore_dc [272, 303, 306]` | dc:p303, dc:p272, dc:p306, dc:p303, dc:p273 | YES (#1) | dc:p272, dc:p303, dc:p286, dc:p306, dc:p317 | YES (#1) |
| Q09 | equation | `fiore_dc [343, 344, 347]` | dc:p347, dc:p344, dc:p348, dc:p346, dc:p345 | YES (#1) | dc:p349, dc:p347, dc:p343, dc:p345, dc:p344 | YES (#2) |
| Q10 | equation | `fiore_semi [32, 33]` | semi:p32, semi:p160, semi:p33, semi:p34, semi:p7 | YES (#1) | semi:p32, semi:p160, semi:p33, semi:p32, semi:p34 | YES (#1) |
| Q11 | text | `fiore_semi [47, 78, 79]` | semi:p47, semi:p56, semi:p48, semi:p111, semi:p49 | YES (#1) | semi:p47, semi:p111, semi:p78, semi:p49, semi:p56 | YES (#1) |
| Q12 | text | `fiore_semi [72, 73, 74]` | semi:p73, semi:p86, semi:p72, semi:p63, semi:p64 | YES (#1) | semi:p73, semi:p74, semi:p72, semi:p79, semi:p86 | YES (#1) |
| Q13 | equation | `fiore_semi [160, 161]` | semi:p159, semi:p160, semi:p161, semi:p179, semi:p103 | YES (#2) | semi:p161, semi:p159, semi:p191, semi:p179, semi:p160 | YES (#1) |
| Q14 | equation | `fiore_semi [205, 206, 241, 244]` | semi:p206, semi:p243, semi:p231, semi:p366, semi:p244 | YES (#1) | semi:p241, semi:p244, semi:p226, semi:p206, semi:p259 | YES (#1) |
| Q15 | table | `fiore_semi [269, 273]` | semi:p270, semi:p269, semi:p274, semi:p315, semi:p279 | YES (#2) | semi:p274, semi:p269, semi:p315, semi:p291, semi:p268 | YES (#2) |

## Demo Video & Links
- Demo video: `<ADD PUBLIC SHAREABLE LINK HERE>`
- Repository: `<ADD PUBLIC REPO LINK HERE>`