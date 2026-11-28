# Explainable Stock Movement Prediction from Prices, News and Tweets

COMP3025 Final Year Project — **Track 2 (2019–2026 Modern Equity Cohort)** with **100% Local Ollama LLM**.

## Cohort & Splits
- **13 US Liquid Equities:** `AAPL`, `MSFT`, `NVDA`, `GOOG`, `META`, `AMZN`, `TSLA`, `DIS`, `WMT`, `JPM`, `V`, `JNJ`, `XOM`
- **Chronological Splits (Zero Random Splitting):**
  - `train`: `2019-01-02` to `2023-12-31`
  - `val`: `2024-01-01` to `2024-12-31`
  - `test`: `2025-01-01` to `2025-12-31`
  - `forward`: `2026-01-01` onward

## Quickstart

### 1. Python 3.11 + CUDA Environment
```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
```

Verify RTX 3050 CUDA support:
```powershell
.venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

### 2. Local Ollama Setup (`qwen2.5:3b`)
```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_ollama.ps1
```

### 3. Run Phase 1 Data & FinBERT Pipeline
```powershell
.venv\Scripts\python.exe scripts\run_phase1_pipeline.py
```
Outputs are saved to `data/raw/` and `data/processed/` (`track2_daily_table.parquet`, `scalers_and_pca.joblib`, `phase1_manifest.json`).

### 4. Run Verification Tests
```powershell
.venv\Scripts\pytest -v
```
