# COMP3025 Final Year Project — Context & Chat History Export

**Project Title:** Explainable Stock Movement Prediction from Prices, News and Tweets: An Ask-and-Answer Investment Advisory Tool  
**Student:** Tan Shuen Xian (ID: 20612945)  
**Supervisor:** Dr. Tissa Chandesa  
**Timeline:** October 2026 – April 2027  
**Workspace:** `c:\Users\shuen\Desktop\FYP`  
**Last Exported:** 2026-11-27

---

## 1. Core Project Overview & Current Prototype Status

### 1.1 Finalized Proposal Summary
* **Objective:** Design, implement, and evaluate an interactive financial ask-and-answer system that predicts short-term (1-day or 5-day) directional stock movements for liquid US-listed equities (e.g., AAPL, MSFT, NVDA, AMZN).
* **System Architecture (Two Phases):**
  * **Phase 1 (Offline):** Ingest and align historical OHLCV prices, financial news, and tweets; train and evaluate baseline and multimodal fusion models under strict chronological/walk-forward splits; configure post-hoc XAI attribution layers; and build a searchable financial glossary knowledge base.
  * **Phase 2 (Online):**
    * **Question Parsing (LLM):** Extracts target ticker and horizon from plain-language (English) queries and flags unsupported stocks or off-topic questions.
    * **Data Retrieval (Code):** Validates ticker and fetches live/recent prices, news, and tweets via APIs with training-identical preprocessing and strict timestamp cutoffs.
    * **Analysis (Trained Model):** Outputs predicted direction (up/down) and probability.
    * **Attribution (XAI):** Extracts top quantitative feature drivers (comparing SHAP, Integrated Gradients, and attention-weight attribution).
    * **Explanation (LLM):** Synthesizes a grounded plain-language response using only the model output, top XAI drivers, fetched headlines/tweets, and retrieved glossary terms, verified by an automated attribution-fidelity check.
* **Candidate Models & Baselines:**
  * Naive Majority / Always-Up baseline
  * Price-only LSTM / GRU (Hochreiter & Schmidhuber, 1997; Cho et al., 2014)
  * Text-only FinBERT Classifiers (Araci, 2019)
  * Gradient-Boosted Trees (`XGBoost`) (Chen & Guestrin, 2016)
  * Zero-Shot Financial LLM (Liang et al., 2024; OpenAI, 2023)
  * Proposed Early & Late Fusion Models (Wang & Liu, 2022; Chen et al., 2024)
* **Datasets & Evaluation:**
  * **Benchmarks:** FNSPID (Dong et al., 2024), ACL18 (Xu & Cohen, 2018), and CIKM18 (Wu et al., 2018).
  * **Protocol:** Chronological train/val/test splits + walk-forward evaluation, accuracy, macro-F1, MCC, AUC, ablations, long/flat trading simulation with transaction costs (Sharpe ratio, max drawdown), simulated paper-trading run, and end-to-end latency/pipeline checks.

### 1.2 Current Prototype Implementation Status (As of 2026-11-27)
* **Locked-in Engineering Decisions:**
  * **Dataset Track:** **Track 2 (2019–2026 Modern Equity Cohort)** across 13 liquid US equities: `AAPL`, `MSFT`, `NVDA`, `GOOG`, `META`, `AMZN`, `TSLA`, `DIS`, `WMT`, `JPM`, `V`, `JNJ`, `XOM` (with historical symbol aliases `FB -> META`, `GOOGL -> GOOG`).
  * **LLM Runtime:** **100% Local via Ollama** (`http://localhost:11434`, Ollama `0.40.16`, model `qwen2.5:3b`, structured JSON schema output, `temperature=0.0`).
  * **Hardware & Python Environment:** Windows, `NVIDIA GeForce RTX 3050 6GB Laptop GPU`, Python `3.11.15` in `.venv` (via `uv`), `torch==2.6.0+cu124` (CUDA verified).
* **Phase 1 Completed & Verified:**
  * **Configs & Glossary:** `pyproject.toml`, `configs/track2.yaml`, `.env.example`, `.gitignore`, `README.md`, `data/glossary/glossary.json` (31 curated definitions).
  * **Ingestion Modules:** `src/stock_advisor/ingestion/prices.py` (`yfinance` OHLCV), `news_fnspid.py` (surgical HTTP `Range` binary-search slicer over `Zihan1004/FNSPID`), `social_tweets.py` (streams `khaihernlow/stock-tweets-for-sentiment-analysis-and-prediction`, `StephanAkkerman/stock-market-tweets-data`, `StephanAkkerman/financial-tweets-stocks` + spam/privacy filtering via `utils/privacy.py`), and `live_feeds.py` (`yfinance`, Finnhub/Alpaca/yfinance news fallback, StockTwits public stream).
  * **Shared Leak-Free Preprocessing & GPU FinBERT:** `src/stock_advisor/features/alignment.py` (vectorized `XNYS` calendar alignment with `16:00 ET` close, `13:00 ET` early-close, holiday roll-forward, and next-day shift for date-only articles), `indicators.py` (17 causal technical indicators), `text_encoder.py` (GPU `ProsusAI/finbert` `fp16` autocast), `pipeline.py` (train-only 16-dim PCA + `StandardScaler` + `extract_inference_window`), and `scripts/run_phase1_pipeline.py`.
  * **Local Ollama Query Parser:** `src/stock_advisor/advisor/ollama_client.py` and `query_parser.py` (structured extraction + deterministic allowlist/horizon validation).
  * **Phase 1 Manifest Output (`data/processed/phase1_manifest.json`):** `25,805` rows × `67` features (`2019-01-02` to `2026-11-23`), splits `train=16,354` (`<=2023-12-31`), `val=3,276` (`2024`), `test=3,250` (`2025`), `forward=2,925` (`2026+`); `81,333` FNSPID news articles (`2019–2023` daily coverage `40.1%–72.6%`) and `366,236` cleaned tweets (`2020–2022` daily coverage `15.1%–44.6%`); `news_has_modality` & `tweet_has_modality` masks handle sparse/unfilled days.
  * **Automated Tests (`pytest`):** `10/10` passing in `21.70s` (`test_privacy.py`, `test_alignment_no_leakage.py`, `test_pipeline_parity.py`, `test_query_parser.py` including live `qwen2.5:3b` round-trip).
* **How to Run Phase 1 Commands Today:**
  * Start Ollama: `powershell -ExecutionPolicy Bypass -File scripts\setup_ollama.ps1`
  * Run tests: `.venv\Scripts\pytest.exe -v`
  * Re-run Phase 1 (cached): `.venv\Scripts\python.exe scripts\run_phase1_pipeline.py --skip-download`
* **Remaining Work (Phases 2–6):**
  * **Phase 2:** Walk-forward evaluation harness + 4 baselines (Majority, `XGBoost`, Price `LSTM/GRU`, Text-only `FinBERT` head, anonymized Zero-Shot `qwen2.5:3b`).
  * **Phase 3:** Early Fusion & Late Fusion (Gated Multimodal Unit + Temperature Scaling) + `Captum` Integrated Gradients vs. `SHAP` vs. GMU gate comparison (for Interim Report).
  * **Phase 4:** Ablations, Long/Flat trading simulation with transaction costs, and Alpaca Paper Trading run.
  * **Phase 5 & 6:** Glossary FAISS RAG (`all-MiniLM-L6-v2`), grounded explanation generator + automated attribution-fidelity check, FastAPI/Streamlit interactive UI (`app/`), and end-to-end RQ1/RQ4 pipeline evaluation.

---

## 2. Chronological Chat History

### Part A: Proposal Revision & Supervisor Feedback (Gemini Web — October 2026)

* **User:** Asked whether hidden PDF comments and highlights from Dr. Tissa Chandesa could be read from the proposal draft.
* **Assistant:** Extracted all inline red edits and explained that pop-up sticky notes require screenshots or a comment summary export.
* **User:** Shared screenshots of sticky notes across Sections 2, 3, 4, 6, and 7 and requested iterative fixes and tightening.
* **Assistant & User Revisions Completed:**
  * **Introduction & Background (Section 1):** Defined short-term horizons (1-day/5-day), expanded acronyms on first use (OHLCV, LSTM, FinBERT, APIs, XAI), added literature review critique (modality isolation vs. social noise), explicitly added a 3-point research gap paragraph, specified stock examples (AAPL, MSFT, NVDA) and language (`e.g., English`), clarified CS contributions beyond API wrappers, and condensed the section into three concise paragraphs.
  * **Problem Statement (Section 2):** Replaced informal placeholder labels with proper APA citations (`Siala et al., 2026`, `Tong et al., 2024`, etc.), added benchmark citations, and fixed grammar/wording (`are`, `trustworthy`).
  * **Aim & Objectives (Section 3):** Clarified Objective 2 wording on baselines vs. early/late fusion models and broadened Objective 4 beyond a single XAI tool.
  * **Methodology (Section 6):** Numbered Offline/Online phases, converted online steps to unnumbered bold headings, cited third-party datasets (FNSPID, ACL18, CIKM18), converted the Models table into 5 concise bullet points with citations, broadened Explainability (Section 6.6) to evaluate candidate XAI methods (SHAP, Integrated Gradients, attention) before final selection in the interim report, and condensed Evaluation (Section 6.5) and Explainability (Section 6.6).
  * **References & Structure:** Verified all 23 APA 7th references against in-text citations (zero unused references) and removed standalone Literature Review, Risks, and Ethics subsections per user preference.

### Part B: Research Ethics & Scope Check (Gemini Web — November 2026)

* **User (2026-11-07):** Asked how to message Dr. Tissa regarding whether the FYP ethics form is needed when using public financial datasets with no image collection or human participants.
* **Assistant:** Provided concise Microsoft Teams message templates and flagged that any peer-rating survey in the proposal would count as human-participant research requiring consent forms.
* **User (2026-11-11):** Noted that the ethics form had already been submitted and asked how to reply to Dr. Tissa about updating the form later versus dropping tweets to stick strictly to prices and news.
* **Assistant:** Drafted Teams replies offering either to drop tweets in favor of prices/news or to use pre-anonymised benchmark tweet datasets (ACL18/CIKM18) / strip all `@usernames` and user IDs during ingestion.
* **User (Follow-up):** Shared the university's *Research Ethics – Supporting Documents and Guidance* (Code of Conduct, Participant Information Sheet & Consent Form, Privacy Notice, Ethics Amendment Form) and asked if any forms apply.
* **Assistant:** Clarified that Document 1 is read-only, Document 4 is only for post-approval changes, and Documents 2–3 are only triggered if the peer rating survey / user feedback remains in the proposal (otherwise removing the peer survey eliminates human-participant requirements).
* **User:** Requested a brief project summary and a full chat history export for importing into Antigravity.

### Part C: Prototype Planning & Phase 1 Implementation (Antigravity — November 24–27, 2026)

* **Turn 1 — Document Audit & Implementation Plan (2026-11-24):**
  * **User:** Asked Antigravity to read all files in `c:\Users\shuen\Desktop\FYP` (`other_chathistory.md`, `TC_20612945_porposal.pdf`, `for interim.docx`) and produce a prototype implementation plan including datasets and LLM choices.
  * **Assistant:** Audited all three documents, inspected local hardware (`NVIDIA GeForce RTX 3050 6GB Laptop GPU`, Python `3.14.2` system default), and verified dataset schemas/dates online. Flagged 3 catches before coding:
    1. `for interim.docx` (Sections 6 & 7.1) still had two leftover references to *"predicted price"* whereas `TC_20612945_porposal.pdf` specifies **direction + probability**.
    2. `FNSPID` (`1999–2023`) has prices + news (no tweets), while `ACL18/StockNet` (`2014–2016`) and `CIKM18` (`2017`) have prices + tweets (no news), and `NVDA` is absent from `ACL18`. Proposed either Track 1 (strict `2014–2016` academic benchmark) or Track 2 (modern `2019–2026` cohort with `NVDA` and modality-presence masks).
    3. Privacy scrubbing (`@usernames`, URLs) and keeping automated attribution-fidelity checks decoupled from optional peer surveys per Part B ethics context.
  * Proposed a full 6-phase architecture, `ProsusAI/finbert` for text encoding, `Gemini 2.5 Flash` or local `Ollama` (`qwen2.5:3b`) for parsing/explanations, `Captum` IG / `SHAP` / GMU attention for XAI, `all-MiniLM-L6-v2` + `FAISS` for glossary RAG, and `Streamlit` + `FastAPI` for the UI.

* **Turn 2 — Environment Provisioning & Phase 1 Build (2026-11-24):**
  * **User:** Selected: `1. use track 2`, `2. 100% via ollama`, `3. yes` (scaffold repo, set up Python 3.11 environment, and build Phase 1 pipeline).
  * **Assistant:**
    1. Scaffolded repo config, package skeleton (`src/stock_advisor/`), and 31-entry `data/glossary/glossary.json` while keeping the 3 original files untouched.
    2. Provisioned Python `3.11.15` in `.venv` via `uv` with `torch==2.6.0+cu124` (CUDA verified on RTX 3050) and all project dependencies; installed Ollama `0.40.16` via `winget`, started `ollama serve`, and pulled `qwen2.5:3b`.
    3. Implemented privacy scrubber (`privacy.py`), vectorized `XNYS` leak-free session aligner (`alignment.py`—catching and fixing a `pandas 3.1.1` microsecond-vs-nanosecond timestamp resolution issue via `.as_unit("ns")`), 17 causal price indicators (`indicators.py`), GPU `ProsusAI/finbert` encoder (`text_encoder.py`), shared offline/inference pipeline (`pipeline.py`), `yfinance` loader (`prices.py`), surgical HTTP `Range` binary-search slicer for `FNSPID` (`news_fnspid.py`), Hugging Face cashtag tweet ingestor (`social_tweets.py`), live API adapters (`live_feeds.py`), and local Ollama structured `QueryParser` (`ollama_client.py`, `query_parser.py`).
    4. Executed `scripts/run_phase1_pipeline.py`, generating `track2_daily_table.parquet` (`25,805` rows × `67` features across 13 tickers, `81,333` FNSPID news rows, `366,236` cleaned tweets), `scalers_and_pca.joblib`, and `phase1_manifest.json`.
    5. Ran `.venv\Scripts\pytest.exe -v -rs` across all 4 test files (`test_privacy.py`, `test_alignment_no_leakage.py`, `test_pipeline_parity.py`, `test_query_parser.py`): **`10/10` passed** (`0` failed, `0` skipped), including live `qwen2.5:3b` query parsing and offline-vs-inference tensor parity (`1e-5` on price/mask columns, `5e-3` across FP16 FinBERT columns).

* **Turn 3 — Clarification on Post-Training (2026-11-24):**
  * **User:** Asked whether post-training is not needed or was already done for the prototype.
  * **Assistant:** Clarified that:
    * `qwen2.5:3b` (Ollama) is **not post-trained** and **should not be post-trained**—both the online parser/explainer (proposal Section 6.6: off-the-shelf LLM constrained by structured XAI + glossary RAG + fidelity check) and the Zero-Shot LLM baseline (Section 6.4) intentionally avoid LLM fine-tuning to prevent look-ahead leakage and numerical hallucinations.
    * `ProsusAI/finbert` is already domain fine-tuned for financial sentiment; only a lightweight movement classifier head needs training in Phase 2.
    * The predictive models (`XGBoost`, `LSTM/GRU`, `Early Fusion`, `Late Fusion`) **do** require supervised offline training on the `2019–2023` split, scheduled next in Phases 2 & 3.

* **Turn 4 — Clarification on Current Usability (2026-11-24):**
  * **User:** Asked how to use the prototype right now.
  * **Assistant:** Explained that only Phase 1 (data ingestion, GPU FinBERT features, live adapters, and Ollama `QueryParser`) is implemented so far, while trained predictors (`models/`), XAI/RAG explanation synthesis, and the web UI (`app/`) remain for Phases 2–6. Provided PowerShell commands to start Ollama, test `QueryParser`, test `live_feeds`, and run `pytest`.

* **Turn 5 — Export Consolidated Chat History (2026-11-27):**
  * **User:** Requested exporting this chat history into a single Markdown file replacing `other_chathistory.md`.
  * **Assistant:** Consolidated Parts A, B, and C plus the verified Phase 1 implementation state into `other_chathistory.md`.
