# Fair Income Prediction with Genetic Algorithms

CSE 848 Evolutionary Computation, final project, Trisha Bora

This project uses evolutionary algorithms to build income classifiers that balance two objectives:

- **F1-score** for predicting income above $50,000 (maximize)
- **Statistical disparity** between men and women, D = |P(ŷ=1 | male) − P(ŷ=1 | female)| (minimize)

The data is the Folktables ACSIncome task for Michigan, 2018 (50,008 people), split 70/15/15 into training,
validation and test sets with seed 10. Ohio 2018 is used as an extra test set in Experiment 10. The method builds
on the bi-objective feature selection of Rehman et al. (2022).

## Notebooks

| Exp. | Notebook | What it does |
|---|---|---|
| 1 | `data_mid.ipynb` | NSGA-II and SPEA2 feature selection in pymoo |
| 2 | `data_mid_deap.ipynb` | The same in DEAP |
| 3 | `pymoo_vs_deap_nsga2_spea2.ipynb` | pymoo vs DEAP side by side, with test-set evaluation |
| 4 | `fairness_accuracy_deap_pymoo.ipynb` | Accuracy instead of F1; improved DEAP (no duplicate offspring) |
| 5 | `fairness_unawareness_deap.ipynb` | Fairness through unawareness: SEX and RAC1P removed from the inputs |
| 6 | `evolve_c_threshold_per_sex_deap.ipynb` | Also evolves the regularization C and the decision threshold(s), including one threshold per sex |
| 7 | `adaptive_mutation_data_mid.ipynb` | Standard vs MI-guided vs adaptive mutation, 30 seeds |
| 8 | `gp_vs_fs_same_budget_three_cases.ipynb` | Genetic programming vs feature selection at the same budget (800 and 10,000 evaluations), three cases |
| 8 | `gp_vs_fs_same_budget_three_cases_parallel.ipynb` | The same, with parallel GP evaluation |
| 9 | `nsga2_gp_baseline_original_unaware.ipynb` | NSGA-II and GP vs exhaustive search, greedy selection and the all-feature model |
| 9 | `nsga2_gp_baseline_original_unaware_parallel.ipynb` | The same, with every method run in parallel and a comparison of 1, 2, 4 and 8 cores |
| 10 | `michigan_to_ohio_deap.ipynb` | Train and select on Michigan, test on Ohio |

Each notebook runs on its own, from top to bottom.

## Requirements

Python 3.9 or newer and:

```
pip install numpy pandas scikit-learn matplotlib deap pymoo folktables scipy sympy
```

## Data

On the first run, Folktables downloads the 2018 ACS 1-year person data (this needs an internet connection) and the
notebook saves it as a CSV file next to itself, for example `Michigan_ACSIncome_2018.csv`. Later runs read the CSV.


## Use of AI tools

Claude (Anthropic) and ChatGPT (OpenAI) helped with designing the experiments, writing and improving the code
(including the parallel evaluation), interpreting the results and writing the report.
