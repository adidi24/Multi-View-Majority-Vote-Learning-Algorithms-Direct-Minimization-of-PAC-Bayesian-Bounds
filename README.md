# Multi-View Weighted Majority Vote Learning: Direct Minimization of PAC-Bayesian Bounds

`mvpb` implements PAC-Bayesian bounds and learning algorithms for weighted majority votes. It learns weights over views and over the voters within each view. An [earlier version of the manuscript](https://arxiv.org/abs/2411.06276) is available as a preprint.

## Installation

Use Python 3.11 and run the commands from the repository root.

```sh
python -m pip install -r requirements.txt
```

Install `psutil` to run the experiment queue and `tabulate` to generate Markdown reports.

```sh
python -m pip install psutil tabulate
```

## Data

| Dataset Name      | Original Location | Already Multiview | Number of Views | Number of Samples | Number of Classes | Size    |
|-------------------|-----------------|-------------------|-----------------|-------------------|-------------------|---------|
| aloi_csv        | [ELKI Multi-View Clustering Data Sets Based on ALOI](https://doi.org/10.5281/zenodo.6355684)        | Yes      | 4               | 110250              | 1000                | 673,4 MB   |
| corel_features         | [corel_images (1k)](https://www.kaggle.com/datasets/elkamel/corel-images)        | No      | 7               | 1000              | 10                | 29,9 MB  |
| MNIST_1         | [Multiview Dataset MNIST](https://github.com/goyalanil/Multiview_Dataset_MNIST)        | Yes      | 4               | 70000               | 10                 | 318,7 MB   |
| MNIST_2         | [Multiview Dataset MNIST](https://github.com/goyalanil/Multiview_Dataset_MNIST)        | Yes      | 4               | 70000               | 10                 | 338,3 MB   |
| Fash_MNIST_1         | [fashion-mnist](https://github.com/zalandoresearch/fashion-mnist)        | No      | 4               | 70000               | 10                 | 155,6 MB   |
| Fash_MNIST_2         | [fashion-mnist](https://github.com/zalandoresearch/fashion-mnist)        | No      | 4               | 70000               | 10                 | 177,6 MB   |
| EMNIST_Letters_1         | [The EMNIST Dataset](https://www.nist.gov/itl/products-and-services/emnist-dataset)        | No      | 4               | 70000               | 10                 | 201,1 MB   |
| EMNIST_Letters_2         | [The EMNIST Dataset](https://www.nist.gov/itl/products-and-services/emnist-dataset)        | No      | 4               | 70000               | 10                 | 227,7 MB   |
| mfeat         | [Multiple Features](https://archive.ics.uci.edu/dataset/72/multiple+features)        | Yes      | 6               | 2000               | 10                 | 17,5 MB   |
| mfeat-large         | [THE MNIST DATABASE](http://yann.lecun.com/exdb/mnist/)        | No      | 6               | 70000               | 10                 | 389,5 MB   |
| Mushroom         | [Mushroom](https://archive.ics.uci.edu/dataset/73/mushroom)        | No      | 2               | 8124               | 2                 | 0.4 MB   |
| NUS-WIDE-OBJECT         | [NUS-WIDE (LITE)](https://lms.comp.nus.edu.sg/wp-content/uploads/2019/research/nuswide/NUS-WIDE.html)        | Yes      | 5               | 30000               | 31                 | 231,4 MB   |
| PTB-XL-plus         | [PTB-XL+](https://physionet.org/content/ptb-xl-plus/1.0.1/)        | Yes      | 3               | 21800               | 5 Superclasses                 | 248 MB   |
| ReutersEN         | [ReutersEN](http://membres-lig.imag.fr/grimal/)        | Yes      | 5               | 1200               | 6                 | 22,1 MB   |

Prepared data are listed in the [OSF project](https://osf.io/xh5qs/?view_only=966ab35b04bd4e478491038941f7c141) and in the [DagsHub project](https://dagshub.com/adidi24/Multi-View-Majority-Vote-Learning-Algorithms-Direct-Minimization-of-PAC-Bayesian-Bounds). Put each prepared dataset in its corresponding folder under `data/`. If you have access to the DagsHub DVC remote, replace the placeholders with your credentials and configure them locally.

```sh
dvc remote modify origin --local access_key_id YOUR_ACCESS_KEY
dvc remote modify origin --local secret_access_key YOUR_SECRET_KEY
dvc pull
```

- **MFeat.** The manuscript experiments use `data/mfeat-large/`, a six-view representation derived from MNIST. The loader expects one `mfeat-<view>-train.csv` and one `mfeat-<view>-test.csv` for each of the six views. The UCI Multiple Features data are listed separately as `data/mfeat/`.
- **PTB-XL+.** Put the prepared feature files under `data/PTB-XL-plus/`. For patient-level splits, download `ptbxl_database.csv` from [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) and place it at `data/PTB-XL-meta/ptbxl_database.csv`.

## Manuscript experiments

The manuscript uses `--version paper`. By default this mode uses paired seeds and reserves half of the labeled training observations for learning the vote weights and evaluating the certificate. It fits preprocessing and voters on the other half. Test observations are reserved for estimating test error.

After preparing `mfeat-large`, run a short check with one seed and 20 weight updates. The main experiment uses ten seeds (0 through 9) and 1,000 updates.

```sh
python experiments/run_experiments.py --version paper --dataset mfeat-large --task ovo:4:9 --configs weak_learner --s-labeled 0.5 --alphas 1 --bounds TND_inv --runs 1 --max-iter 20 --out results-smoke
```

| Script | Purpose |
| --- | --- |
| [`run_grid.py`](experiments/run_grid.py) | Run the binary grid. Stage 1 uses 10% and 50% labeled data with KL and Rényi order 1.1. Use `--version paper --constraint-method barrier` for the main grid. |
| [`run_ablation_queue.py`](experiments/run_ablation_queue.py) | Schedule multiclass, noise, and ablation experiments. Use `--dry-run` to inspect the selected stages before launching jobs. |
| [`run_plan_xp.py`](experiments/run_plan_xp.py) | Run individual comparisons, including concatenation under Rényi, weight ablations, and perturbations of individual views. |
| [`analyze_plan_xp.py`](experiments/analyze_plan_xp.py) | Aggregate saved results from `results-paper-main/` and `results-plan-xp/`. Use `--root` to point to their parent directory. |

For example, preview the multiclass and noise jobs, then aggregate the main binary comparison once the corresponding result files are available.

```sh
python experiments/run_ablation_queue.py --results-root . --stages multiclass plan-noise --dry-run
python experiments/analyze_plan_xp.py --root . main
```

The notebooks and the CSVs in [`results/`](results/) document earlier runs. The scripts above run and summarize the revised experiments.

## Learner API

The learners and experiment scripts accept `version="paper"` (CLI `--version paper`). Existing calls use `legacy`. On a fitted learner, pass the same independent `labeled_data=(X_cert, y_cert)`, `incl_oob=False`, `alpha`, and confidence options to `optimize_Q` / `optimize_rho` and `bound`. Extra unlabeled observations used for disagreement must be independent of voter fitting and distinct from the labeled observations. The sampling assumption applies to the underlying observational units.

The ten trainable objectives use the same formula during optimization and reporting. PBkl, TND, TND_DIS and DIS minimize the lambda/gamma expressions analytically at each posterior (also when the historical `optimise_lambda_gamma` flag is passed). Their `_inv` variants use closed binary-kl intervals. Cbound and DIS require binary labels. C_TND uses the upper variance and lower margin gap and returns one when the upper Gibbs risk reaches one half. The appendix Gibbs-risk functions are `mcallester_gibbs` and `catoni_gibbs` in `mvpb.bounds.paper`. Catoni's parameter must be fixed independently of the certification sample.

For an individual bound the default budget is shared over its distinct losses. `simultaneous=True` gives each of risk, joint error and disagreement one third of the budget, allowing selection across these vote bounds for the same voter family, priors and samples. The runner uses this setting. Each single-view or concatenated baseline has its own certificate.

The CLI accepts `--cert-fraction` to change the share of labeled observations reserved for certification. For C-tandem, `barrier` uses a fixed barrier parameter of 100. The `barrier_growing` option starts at 1, multiplies by 1.5 every 25 updates, and caps the parameter at 100. The optional `cooper_nupi` optimizer requires `cooper-optim`. The certificate is evaluated at the final weights without the optimization penalty.

## Acknowledgements

The `mvpb` package is slightly inspired by the implementation from <https://github.com/StephanLorenzen/MajorityVoteBounds.git>.

We also took the implementation of the *Deep Neural Decision Forests(dNDF)* in PyTorch from <https://github.com/jingxil/Neural-Decision-Forests.git> with minor modifications.

The inverted-KL optimization code is adapted from <https://github.com/paulviallard/ECML21-PB-CBound>.
