<div align="center">

# SPCTC - Superconductor Critical Temperature: Repeated Materials, Grouped Folds and Undiscovered Families
### 21,263 Records, 15,542 Formulas, 3,365 Element Sets, LightGBM under Three K-Fold Schemes and Leave-One-Family-Out

<br/>

![Data](https://img.shields.io/badge/Data-UCI%20464%20Superconductivity-111827?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Model](https://img.shields.io/badge/Model-LightGBM-0F766E?style=flat-square)
![Charter](https://img.shields.io/badge/Charter-ELMAS.md%20Compliant-0F766E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

<br/>

**A model that predicts the critical temperature (Tc) of a superconductor from its composition is meant to screen new materials. The usual shuffled split tests it on variants of materials it has already seen. This project measures how the error grows as "new" becomes stricter, up to a whole family that was never in training.**

</div>

<br/>

<table align="center">
<tr>
<td align="center"><h2>9.26 → 12.83 K</h2><sub>RMSE, shuffled records vs folds grouped by element set</sub></td>
<td align="center"><h2>21.5 vs 4.7 K</h2><sub>iron-based superconductors: measured vs predicted mean Tc when the family is unseen</sub></td>
<td align="center"><h2>0 %</h2><sub>of unseen iron-based or MgB2-type records predicted above 30 K</sub></td>
<td align="center"><h2>2.5 K</h2><sub>median Tc spread between records of the same formula</sub></td>
</tr>
</table>

---

## Table of Contents

1. [Problem & Design](#problem--design)
2. [Data Audit](#data-audit)
3. [Results](#results)
4. [Visual Evidence](#visual-evidence)
5. [Limits](#limits)
6. [Quickstart & Reproduction](#quickstart--reproduction)
7. [Project Structure](#project-structure)
8. [Conclusion](#conclusion)
9. [Author](#author)

---

## Problem & Design

- **Data:** Hamidieh (2018), UCI id 464. `train.csv` holds 81 features computed from each formula (means, entropies, ranges of atomic mass, radius, valence...) and Tc. `unique_m.csv` holds the formula and element counts, row-aligned.
- **Model:** LightGBM (600 trees, 63 leaves). Hamidieh's paper reports about 9.5 K RMSE with a comparable boosted model and random splits.
- **Three K-fold schemes**, 5 folds each:
  1. shuffled records;
  2. grouped by formula: all measurements of `YBa2Cu3O7` stay in one fold;
  3. grouped by element set: `YBa2Cu3O7` and `YBa2Cu3O6.5` (same elements, other proportions) stay together.
- **Leave one family out:** cuprates (Cu and O), iron-based (Fe with As, Se, P or Te) and MgB2-type are each removed from training and predicted, as if they had not been discovered.

---

## Data Audit

| Check | Value |
|---|---:|
| Records | 21,263 |
| Distinct formulas | 15,542 |
| Records whose formula appears more than once | 7,982 |
| Distinct element sets | 3,365 |
| Records whose 81 features are identical to another record's | 8,511 |
| Median Tc spread among records of the same formula | 2.5 K |
| Repeated formulas whose Tc spread exceeds 10 K | 24.1 % |

| Family | Records | Mean Tc (K) | Max Tc (K) |
|---|---:|---:|---:|
| Cuprate | 10,532 | 59.9 | 143.0 |
| Iron-based | 1,742 | 21.5 | 65.0 |
| MgB2-type | 336 | 30.6 | 41.4 |
| Other | 8,653 | 6.2 | 185.0 |

- The features are computed from the formula only, so **two records of one formula have identical inputs and can have different targets** (different samples, pressures or papers). That spread is a floor no model can beat.
- Proportions change little between variants of one compound: grouping by element set is the closest proxy here for "a material system not seen before".

---

## Results

| Scheme | RMSE (K) | R² |
|---|---:|---:|
| Shuffled records | 9.26 | 0.927 |
| Grouped by formula | 9.51 | 0.923 |
| Grouped by element set | **12.83** | 0.860 |

| Held-out family | Records | Measured mean Tc | Predicted mean Tc | RMSE | Measured > 30 K | Predicted > 30 K |
|---|---:|---:|---:|---:|---:|---:|
| Cuprate | 10,532 | 59.9 | 21.6 | 47.5 | 75.9 % | 13.9 % |
| Iron-based | 1,742 | 21.5 | 4.7 | 20.9 | 24.6 % | 0.0 % |
| MgB2-type | 336 | 30.6 | 5.2 | 27.4 | 69.3 % | 0.0 % |

- **Grouping by formula barely matters** (+0.25 K): repeated formulas are already close to their neighbours.
- **Grouping by element set adds 39 %.** Most of the shuffled score comes from predicting variants of known compounds.
- **A new family is predicted as "ordinary".** Without iron-based examples, the model gives them 4.7 K on average and none above 30 K. The 2008 discovery of iron-based superconductors would not have been flagged by this screen.

---

## Visual Evidence

<p align="center"><img src="images/spctc_validation_schemes.png" width="70%"/></p>
<p align="center"><img src="images/spctc_family_holdout.png" width="70%"/></p>
<p align="center"><img src="images/spctc_predicted_vs_actual.png" width="90%"/></p>

---

## Limits

- Families are assigned by simple element rules; a few compounds may be misfiled.
- The dataset has no pressure, sample quality or publication date, so the spread within a formula cannot be explained, and a true "discovered later" split is not possible.
- One model type. The point is the evaluation, not the model.

---

## Quickstart & Reproduction

```powershell
pip install -r requirements.txt
.\run.ps1                       # or: python main.py (about 2-3 minutes)
python -m pytest -q             # 9 tests
```

The UCI archive is committed in `data/raw/superconductivity.zip` (and downloaded again if removed). The notebook `notebooks/spctc_superconductor_validation_study.ipynb` runs the pipeline and shows every table and figure.

---

## Project Structure

```text
SPCTC/
├── main.py
├── data/raw/superconductivity.zip
├── src/
│   ├── core/            # config, contracts
│   ├── ingestion/       # both tables, alignment check, formula, element set, family, audit
│   ├── modeling/        # LightGBM regressor
│   ├── evaluation/      # three K-fold schemes, leave-one-family-out
│   └── visualization/
├── notebooks/
├── artifacts/results.json
├── tests/
└── images/
```

---

## Conclusion

"Predicts Tc to 9 K" is true for variants of known compounds. For a new element system the error is 13 K, and for a new family the model is useless as a discovery tool: it has no way to predict a behaviour it has never seen. A screening model should be validated with groups that match the question it is meant to answer.

---

## Author

**elm-as** · ElmasCore, "From Data to Systems" · part of the [DataScience hub](https://github.com/elm-as/DataScience)

Data: Hamidieh, K. (2018), "A data-driven statistical model for predicting the critical temperature of a superconductor", Computational Materials Science 154; UCI Machine Learning Repository, id 464, CC BY 4.0. Source records from the Japanese National Institute for Materials Science (SuperCon).
