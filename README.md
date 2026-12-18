# futures-microstructure-lab

Small, reproducible studies of how CME futures trade, built on [Databento](https://databento.com) market data. Each study is a notebook backed by tested functions in `src/fml/`, with every download cost-checked and cached.

## Study 1: How liquidity moves at a futures roll

Daily bars and instrument definitions for every ES, NQ, ZN and GC contract, 2018-2026 ([notebook](notebooks/01_futures_roll.ipynb)).

**This month's ES roll happened in one session.** On Friday 11 December the expiring December contract still traded more than eight times as much as March. On Monday 14 December, four sessions before expiry, March took the lead, and the next day it had 86% of the volume. Calendar-spread volume peaked the same day at 1.3 million contracts.

![ES roll, December 2026](reports/figures/01_es_roll_dec2026.png)

**Timing depends on the product, and it is very regular.** In all 36 quarters, ES and NQ volume moved 3-5 sessions before expiry. ZN (median 16 sessions) and gold (median 21) move weeks earlier because they are physically delivered and holders leave before first notice day. Databento's continuous symbols follow the same pattern: `ES.v.0` switches 1-2 sessions after the volume crossover, `ES.n.0` 2-3, while `ES.c.0` stays on the expiring contract until it stops trading.

![Roll timing by market](reports/figures/01_roll_timing.png)

**Splicing front-month prices invents returns.** From 2018 to 2026 a rolled ES position returned 129%, but a series that simply joins front-month closes shows 168%. The extra 39 points are roll gaps that no position earned: ES futures trade above the index when interest rates exceed the dividend yield, and since 2023 each roll has added about 1%. For gold the error is 81 points (181% against 100%). Any backtest or risk model on continuous futures needs return-chained or back-adjusted prices.

![Naive splice vs rolled position, ES](reports/figures/01_es_naive_vs_rolled.png)

## How to reproduce

```bash
git clone https://github.com/harryalgo08/futures-microstructure-lab.git
cd futures-microstructure-lab
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then put your DATABENTO_API_KEY in .env
jupyter notebook notebooks/01_futures_roll.ipynb
pytest                         # unit tests on synthetic data, no API calls
```

| Study | Databento cost (Dec 2026 prices) |
|---|---|
| 1 · Futures roll | about US$6.60 |

`fml.client.safe_get_range` prices every request with `metadata.get_cost` first, refuses anything above `MAX_COST_USD` (default US$5 per request), caches the file in `data/`, and logs each charge to `data/spend_log.csv`. Re-running a notebook costs nothing.

## Data

- Dataset `GLBX.MDP3` (CME Globex), schemas `ohlcv-1d` and `definition`.
- Parent symbology (`ES.FUT`, `NQ.FUT`, `ZN.FUT`, `GC.FUT`) for all contract months and spreads; continuous symbology (`ES.v.0`, `ES.c.0`, `ES.n.0`) for the comparison.
- Raw market data is licensed and is not redistributed here; the notebooks download it with your own key.

## About me

Harry Do, buy-side investor in Ho Chi Minh City and former futures trader (Vietnamese index futures), building market-data and research tools in Python. My own early backtests made the splicing mistake above, which is why this was the first study. [LinkedIn](https://www.linkedin.com/in/harry-do-a3b538170/)

Code is MIT licensed.
