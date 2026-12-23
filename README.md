# Credit Risk PD Scorecard

A probability of default (PD) model on LendingClub loans. I compared a logistic regression scorecard with a gradient-boosted tree model, and looked at how different approval cut-offs affect defaults.

## Results

Tested on loans issued July–December 2015, after the training period.

| Model | AUC | Gini | KS |
|---|---:|---:|---:|
| **Logistic scorecard** | **0.675** | **0.350** | **0.258** |
| Gradient-boosted trees | 0.679 | 0.358 | 0.268 |
| LendingClub sub_grade | 0.691 | 0.382 | 0.311 |
| FICO only | 0.617 | 0.234 | 0.174 |

![ROC on test set](reports/figures/roc_test.png)

The scorecard held up on new data (Gini 0.353 train, 0.350 test; PSI 0.006). Gradient boosting was slightly better on test but overfit (train Gini 0.60), so I kept the scorecard since it's easier to explain. LendingClub's own grade was still the best, likely because it uses far more data and underwriting information than my ~11,500 training loans.

## Approval cut-off

I ranked test borrowers by predicted risk and compared approving different shares of them.

| Approval rate | Default rate (approved) | Defaulters declined | Losses vs approving all |
|---|---:|---:|---:|
| 100% | 14.6% | 0% | 100% |
| 90% | 13.2% | 19% | 82% |
| **80%** | **11.8%** | **35%** | **65%** |
| 70% | 10.5% | 50% | 53% |
| 50% | 8.3% | 71% | 32% |

At 80% approval, the default rate drops from 14.6% to 11.8% and losses fall by 35%. Lower approval cuts losses further but turns away more borrowers. A real cut-off would also need interest income, funding costs and recoveries, which I didn't include.

## Data

[LendingClub dataset on Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club), 3% random sample (`src/make_sample.py`). Data not included in the repo.

Individual, 36-month loans issued 2007–2015: **18,557 loans, 13.9% default rate**.
- Default = Charged Off or Default
- Non-default = Fully Paid
- Loans still running were excluded

## How I built it

1. Removed 38 columns recorded after lending (payments, recoveries, updated FICO, hardship, settlement)
2. Removed `zip_code` and `addr_state` to avoid location proxies
3. Added credit history length, payment-to-income, and `dti_incl_loan` (DTI including the new loan, IV 0.063 → 0.111)
4. Trained on Jan 2013–Jun 2015, tested on Jul–Dec 2015
5. WoE binning, kept IV ≥ 0.02, dropped correlations above 0.7, fitted logistic regression on 14 variables
6. Scaled to points: 600 = 50:1 odds, +20 points doubles the odds

## Exploratory analysis

![Default rate by grade and FICO](reports/figures/default_by_grade_and_fico.png)

Default rates rise from 5.4% (Grade A) to 64.7% (Grade G). FICO 660–679 borrowers default about 4.6× more than FICO 750+.

## Limitations

- 3% sample only
- Individual 36-month loans only
- Slightly under-predicts defaults in the riskiest deciles
- Cut-off ignores interest income and recoveries
- Funded loans only; rejected applicants unknown

## Repository

```text
notebooks/        01_explore → 05_sprint_c
src/              clean, features, eda, woe, scorecard, evaluate, challenger, strategy
reports/figures/  charts
```

```bash
git clone https://github.com/jayczw04/credit-risk-modelling.git
cd credit-risk-modelling
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/make_sample.py  
```

**Jay** · [LinkedIn](https://www.linkedin.com/in/jaychong04)