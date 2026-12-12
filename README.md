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

## Settings

The main settings are at the top of each notebook:

- `SEED = 10` for every single run; Experiment 7 also uses seeds 10–39
- Population 40 and 20 generations (800 evaluations) for feature selection; GP also uses 200 × 50 = 10,000
- HUX crossover with probability 0.5 and bit-flip mutation with probability 0.05 per bit

## Parallel runs

The two `_parallel` notebooks write helper modules next to themselves when they run:

- `gp_parallel.py`: scores GP trees in worker processes
- `lr_parallel.py`: fits logistic-regression models in worker processes (Experiment 9 only)

Set the number of worker processes in the settings cell:

```python
N_JOBS = None               # None = all CPU cores, 1 = serial
CORE_COUNTS = [1, 2, 4, 8]  # core counts compared in section 9 of the Experiment 9 notebook
```

Every random choice stays in the main process, so a parallel run gives exactly the same results as a serial run.
The worker modules work with both the `fork` (Linux) and `spawn` (macOS, Windows) start methods.

## Run time

Most notebooks finish in under a minute on a laptop. Experiment 7 (30 seeds × 3 mutations × 2 algorithms) and
section 9 of the parallel Experiment 9 notebook (every method rerun for each core count) take a few minutes.

## Outputs

Tables and figures are printed in the notebooks. Some notebooks also save them to a results folder next to the
notebook, for example `nsga2_gp_baseline_original_unaware_results/`.

## References

- Ding, F., Hardt, M., Miller, J., & Schmidt, L. (2021). Retiring Adult: New datasets for fair machine learning. NeurIPS.
- Rehman, A. U., et al. (2022). Fair feature subset selection using multiobjective genetic algorithm. GECCO Companion.
- Deb, K., Pratap, A., Agarwal, S., & Meyarivan, T. (2002). A fast and elitist multiobjective genetic algorithm: NSGA-II. IEEE TEVC, 6(2), 182–197.
- Zitzler, E., Laumanns, M., & Thiele, L. (2001). SPEA2: Improving the Strength Pareto Evolutionary Algorithm. TIK-Report 103, ETH Zurich.
- Koza, J. R. (1992). Genetic Programming. MIT Press.
- Blank, J., & Deb, K. (2020). pymoo: Multi-objective optimization in Python. IEEE Access, 8, 89497–89509.
- Fortin, F.-A., et al. (2012). DEAP: Evolutionary algorithms made easy. JMLR, 13, 2171–2175.

## Use of AI tools

Claude (Anthropic) and ChatGPT (OpenAI) helped with designing the experiments, writing and improving the code
(including the parallel evaluation), interpreting the results and writing the report.
