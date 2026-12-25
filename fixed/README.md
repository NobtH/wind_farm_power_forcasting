# Corrected experiments

Same models as in `src/weather_soh_power_2.py` and `notebooks/`, with the data handling corrected.

| File | Purpose |
|---|---|
| `prepare_data.py` | Builds one file per turbine from the raw EDP exports (left join with the met mast) |
| `weather_soh_power_fixed.py` | Proposed two-layer model, with and without the condition (SoH) stream, plus a power-curve reference |
| `baseline_models.py` | TimeBase, TQNet, iTransformer, PMDformer and LSTM, copied unchanged from the notebooks |
| `run_baselines.py` | Trains the baselines with history only (`hist`) or with future weather (`fw`) |
| `run_all.py` | Runs everything, one run at a time and at low priority; can be stopped and restarted |
| `summarise.py` | Prints MAE and RMSE for all finished runs |

## What was corrected

- **Join.** The met mast is silent for about four months in early 2017. The inner join dropped about 17,700 time steps per turbine; the left join keeps them.
- **Missing power.** The validity mask is taken before gaps are filled, so filled values never enter a loss or a metric.
- **Splits.** Train is 2016, validation January to June 2017, test July to December 2017, assigned by target time. No target step is shared between splits.
- **Normal-behaviour models.** Fitted without the 10 days before and after each logged failure of the same turbine.
- **Baselines.** Same test points, same training budget (40 epochs, patience 8) and, by default, the same future covariates as the proposed model. `--weather original` restores the three used in the notebooks, one of which is possible power.

Future covariates are measured values (oracle weather), not forecasts.

## Running

The data are not in this repository. Put the EDP Excel files in `data/turbine_data/` and the failure log in
`data/failure_data/merged_htw_failures_no_T09.csv`, then:

```bash
pip install -r requirements.txt
python fixed/prepare_data.py
python fixed/run_all.py
python fixed/summarise.py
```

A 4 GB GPU is enough. MAE and RMSE are divided by each turbine's standard deviation of power in 2016.
