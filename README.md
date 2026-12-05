# Yubi Challenge — Adversarial Market-Making Agent

> **Problem Statement 3:** *Adversarial Market-Making Agent* (`yubi-challenge-adversarial-market-maker`)  
> **Candidate:** Vutla Yasaswi Venkat (`VIT-AP | 23BCE9575`)

An enterprise-grade, deterministic L3 market-making system engineered for adverse-selection resilience against informed toxic snipers, momentum sweepers, flash crashes, and spoofing bots.

---

## Architectural Execution Flow

```text
  [Adversarial Order Flow: Noise / Toxic Snipers / Momentum Sweepers / Spoofers]
                                      │  (IOC / MARKET / LIMIT)
                                      ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ LimitOrderBook (L3 FIFO Price-Time Priority, int ticks, STP, Idempotent)│
  └──────────┬──────────────────────────────────────────────────▲───────────┘
             │ L2 Snapshots & Fills                             │ Post-Only Quotes
             ▼                                                  │
  ┌──────────────────────────┐    ┌─────────────────────┐    ┌──┴─────────────────┐
  │ MicrostructureTracker    │───▶│ AdversarialMM       │───▶│ RiskFirewall       │
  │ • Microprice + EWMA Vol  │    │ • AS Inventory Skew │    │ • |q| <= Q_max     │
  │ • VPIN + Signed Flow     │    │ • Asym. Spreads     │    │ • bid < ask        │
  │ • 5-Tick Markout Decay   │    │ • Toxic-Side Fade   │    │ • Kill-Switch Unwind│
  └──────────────────────────┘    └─────────────────────┘    └────────────────────┘
```

---

## Repository Structure

```text
yubi-challenge-adversarial-market-maker/
├── README.md                 # Architectural overview and one-command runbooks
├── SUBMISSION.md             # Concise 8-section engineering report (<= 800 words)
├── Dockerfile                # Reproducible container build (Python 3.14 + uv 0.13.7)
├── Makefile / run.ps1        # One-command test + benchmark execution
├── pyproject.toml / uv.lock  # Strictly pinned dependency graph
├── .streamlit/config.toml    # Dark institutional dashboard theme
├── src/adversarial_mm/
│   ├── core/                 # Fixed-point types, exact BPS_SCALE integer accounting
│   ├── engine/               # O(1)-cancel L3 LimitOrderBook + Pre-Trade RiskFirewall
│   ├── signals/              # Microprice, EWMA vol/jump, OBI, VPIN, markout tracker
│   ├── agents/               # VenueAdapter, TournamentGateway (JSONL), AdversarialMM, Baselines
│   ├── sim/                  # Multi-agent adversarial simulator & 4 stress regimes
│   ├── bench/                # Multi-seed tournament evaluator, ablation, & 2D sensitivity sweep
│   ├── report/               # Self-contained HTML/SVG telemetry report generator
│   ├── ui/                   # Interactive 6-view Streamlit Command Center (ECharts + AppTest)
│   └── cli.py                # `mm-run` CLI entrypoint
└── tests/                    # Unit, Hypothesis property-invariant, AppTest, & E2E suites
```

---

## One-Command Execution Routine (< 15 seconds)

### Option 1: `make run` (POSIX / Git Bash / WSL) or `.\run.ps1` (Windows PowerShell)
Runs the full `pytest` invariant & UI verification suite, executes the 4-scenario × 3-seed head-to-head tournament, prints the console leaderboard, and writes `reports/latest_report.html` + `reports/latest_summary.json`:

```powershell
.\run.ps1
```
or with `uv` directly:
```bash
uv sync --frozen && uv run pytest -q && uv run mm-run --seeds 42 101 2026
```

### Option 2: Docker (Zero Local Setup)
```bash
docker build -t yubi-adversarial-mm .
docker run --rm yubi-adversarial-mm
```

### Launch Interactive Streamlit Command Center
```bash
uv run streamlit run src/adversarial_mm/ui/app.py
```

---

## Verified Benchmark Snapshot (`mm-run --seeds 42 101 2026`)

| Agent | Mean PnL (ticks) | Mean Sharpe | Mean Max DD | Inv RMS | 5-Tick Markout | p99 Latency | Invariant Violations |
|---|---:|---:|---:|---:|---:|---:|---:|
| **AdversarialMM** | **1,685.54** | **2.370** | **1,141.62** | 4.61 | +0.144 | 261.3 µs | **0** |
| VanillaAS | 631.07 | 1.392 | 1,381.54 | **4.55** | **+0.174** | 195.5 µs | 0 |
| NaiveSymmetric | -525.65 | -0.409 | 3,150.77 | 18.07 | +0.000 | 57.5 µs | 0 |
