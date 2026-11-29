# Multi-View Majority Vote Learning Algorithms: Direct Minimization of Oracle PAC-Bayesian Bounds

This repository is the official implementation of ["Multi-View Majority Vote Learning Algorithms: Direct Minimization of Oracle PAC-Bayesian Bounds"]().

The implementation is provided as a module called `mvpb`, which offers an interface for implementing and optimizing PAC-Bayesian bounds specifically designed for multi-view learning.

The `mvpb` module comprises several files and directories, including:

- `multiview_learner.py`: The primary file housing the implementation of the **multi-view** majority vote learning algorithms.

- `bounds/`: A directory containing implementations of the Multi-view PAC-Bayesian `First Order`, `Second Order`, and `C` bounds, found under the `first_order/`, `second_order/`, and `c_bound/` subdirectories, respectively.

- `empirical-evaluation-jupyter.ipynb`: A Jupyter notebook for conducting empirical evaluations and analyses.

## Requirements

To install the required Python packages, you can use the following command:

```sh
pip3 install -r requirements.txt
```

### Downloading the datasets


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

> Datasets can be pulled using DVC, and the files can be browsed on [DagsHub](https://dagshub.com/adidi24/Multi-View-Majority-Vote-Learning-Algorithms-Direct-Minimization-of-PAC-Bayesian-Bounds) storage.
> Or directly from [OSF](https://osf.io/xh5qs/?view_only=966ab35b04bd4e478491038941f7c141).

For DVC setup, use the following commands:

```sh
dvc remote modify origin --local access_key_id your_token 
dvc remote modify origin --local secret_access_key your_token
```

Then, to pull the datasets, simply execute:

```sh
dvc pull
```

## Running Experiments

Run the cells in the following notebooks:
- empirical-evaluation-jupyter.ipynb to reproduce the main experiments.
- empirical-evaluation-dist.ipynb to reproduce the experiments that compare distributions (before and after adding Gaussian noise to the data).
- plot.ipynb to reproduce all the plots in the paper.

> All our results can also be found in .csv format under the results directory.
> We will move the results to DAGsHub storage later.

## Revised paper bounds

The learners and experiment scripts accept `version="paper"` (CLI `--version paper`). Existing calls use `legacy`. On a fitted learner, pass the same independent `labeled_data=(X_cert, y_cert)`, `incl_oob=False`, `alpha`, and confidence options to `optimize_Q` / `optimize_rho` and `bound`. Extra unlabeled observations used for disagreement must be independent of voter fitting and distinct from the labeled observations. The sampling assumption applies to the underlying observational units.

The ten trainable objectives use the same formula during optimization and reporting. PBkl, TND, TND_DIS and DIS minimize the lambda/gamma expressions analytically at each posterior (also when the historical `optimise_lambda_gamma` flag is passed). Their `_inv` variants use closed binary-kl intervals. Cbound and DIS require binary labels. C_TND uses the upper variance and lower margin gap and returns one when the upper Gibbs risk reaches one half. The appendix Gibbs-risk functions are `mcallester_gibbs` and `catoni_gibbs` in `mvpb.bounds.paper`. Catoni's parameter must be fixed independently of the certification sample.

For an individual bound the default budget is shared over its distinct losses. `simultaneous=True` gives each of risk, joint error and disagreement one third of the budget, allowing selection across these vote bounds for the same voter family, priors and samples. The runner uses this setting. Each single-view or concatenated baseline has its own certificate.

```sh
python experiments/run_experiments.py --version paper --dataset mfeat-large --task ovo:4:9 --configs stump --s-labeled 0.5 --alphas 1 --bounds C_TND --constraint-method barrier_growing
```

The paper runner reserves `--cert-fraction` of the labeled observations for certification (default 0.5), fits preprocessing and voters on the rest, uses paired seeds by default and writes to a separate `paper/` subtree of the output directory. Trees use the configured feature fraction. For C_TND, choose `barrier` (fixed), `barrier_growing` or `cooper_nupi`. The growing schedule starts at 1, multiplies by 1.5 every 25 updates and caps at 100. These are configurable learner defaults (`t_start`, `t_growth`, `t_interval`, `t`). Both barriers and Cooper use the same C_TND objective and signed residual, upper Gibbs risk minus one half. Certificates are evaluated at the final posterior without the training penalty.

## Acknowledgements

The `mvpb` package is slightly inspired by the implementation from <https://github.com/StephanLorenzen/MajorityVoteBounds.git>.

We also took the implementation of the *Deep Neural Decision Forests(dNDF)* in PyTorch from <https://github.com/jingxil/Neural-Decision-Forests.git> with minor modifications.

The inverted-KL optimization code is adapted from <https://github.com/paulviallard/ECML21-PB-CBound>.
