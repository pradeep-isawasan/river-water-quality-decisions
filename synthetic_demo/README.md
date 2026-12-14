# Which station record would you review?

Suppose three stations are due for sampling and your team has time to review one record. Would you choose the station with the most frequent recent problems, or the one with the highest forecast risk?

This example uses **fictional stations and measurements**. You can try it offline after installing the packages. The [study workflow](../study/README.md) uses separate code and requires authorised access to the original workbook.

## Run the example

Start in the `synthetic_demo` folder. These commands use Python 3.13 on macOS or Linux. If you already set up and activated the environment in the [main guide](../README.md), start at `python -B walkthrough.py`.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B walkthrough.py
python -B run_demo.py --out example
python -B -m unittest discover -s . -p 'test_*.py' -v
```

[The walkthrough](walkthrough.py) prints one decision. [The full demonstration](run_demo.py) saves the results in a new folder. If `example` already exists, choose another name. The last command runs all eight tests using temporary storage. Leave Python assertions enabled.

## One place for three records

On 26 March 2013, three stations in basin `group-d-2` had previous samples within both limits. The recent-history rule assigned one review to this group. **Hold that one place fixed** and read each column separately. Which station has the highest score?

| Fictional station | Recent history | Risk from concentration forecasts |
|---|---:|---:|
| `sim-d-002` | **23.9%** | 17.6% |
| `sim-d-011` | 8.2% | 13.9% |
| `sim-d-017` | 9.6% | **21.3%** |

Recent history picks `sim-d-002`. The forecast picks `sim-d-017`. The next samples, collected in May, reveal that only `sim-d-002` crossed a limit. Its ammoniacal nitrogen reached 1.5535 mg/L, above 0.9 mg/L. A high reading after both indicators were within limits is a **transition**.

You can check the decision in `example/choices.csv`. Filter to `calendar = daily`, `day = 2013-03-26` and `basin = group-d-2`. A 1 marks a selected record.

- `history__history` and `history__concentration` show the two choices above. The first name sets the number of reviews and the second ranks the records.
- `pick_concentration` is zero for all three records. Given freedom to allocate its own places, the forecast rule used its reviews elsewhere.

## How often did the decision change?

We chose this example after seeing the results. To see how typical it was, open `example/opportunities.csv` and find the row for `development`, 2013 and `history`. Of 49 groups with previous results within limits, 31 received no reviews and seven received enough for everyone. Only **11 groups** offered a choice. The rankings picked different records in five groups. Only the March example changed the number of transitions included.

Now filter `independent.csv` and `matched.csv` to the same network and year with the daily calendar. Each method uses 22 reviews. The table shows the number of transitions on each shortlist.

| Who sets the number of reviews per group? | Ranked by recent history | Ranked by concentration forecasts |
|---|---:|---:|
| Each method chooses independently | 5 | 4 |
| Recent history sets both counts | 5 | 4 |
| Concentration forecasts set both counts | 3 | 4 |

The comparison reverses when the forecast sets the counts. Which records compete for the same places matters. These numbers illustrate the method with invented data.

## Follow the code

1. [Generate visits](synthetic.py). The example uses 18 development stations and nine transfer stations, each sampled six times a year from 2010 to 2014.
2. [Calculate risk](prediction.py). Recent history weights a high reading six visits back half as much as the latest one. Logistic regression estimates the chance of a high reading directly. Ridge regression forecasts each concentration. The code adds pairs of past forecast errors and counts the fraction of scenarios that exceed either limit.
3. [Allocate reviews](allocation.py). Each year the networks receive 22 and 11 reviews respectively, with at least two per basin. The code balances today's records against places saved for later. Only today's choices become final.
4. [Compare decisions](comparisons.py). Try changing how strongly the team reserves places for later visits, or allowing previous highs and previous results within limits to compete in the same group. See the [field guide](SCHEMA.md) for all outputs and timing rules.

The default 200 station resamples illustrate how the difference varies with the mix of stations. Use `--draws 1000` to try more. The generator uses seed 81371 and resampling uses 81372. The tests check reference counts, decision timing, use of past information, reporting limits and review constraints. We tested with CPython 3.13.13 and the [listed package versions](requirements.txt). Numerical changes can affect close rankings.
