# AG-GLNTD

[![tests](https://github.com/dedimti/AG-GLNTD/actions/workflows/tests.yml/badge.svg)](https://github.com/dedimti/AG-GLNTD/actions/workflows/tests.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dedimti/AG-GLNTD/blob/main/demo.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

Reference implementation of **AG-GLNTD: A Damped Global–Local Non-negative Tucker
Decomposition with Guaranteed Convergence for Multi-View Clustering**.

Dedi Irawan, Sudarmaji, Imam Samsudin — Faculty of Computer Science,
Muhammadiyah University of Metro, Lampung, Indonesia.

---

## What this is

Multi-view clustering with a non-negative Tucker decomposition on a compact anchor
representation. The model couples the views through a shared anchor factor and adds
two structural terms: a **global centred-Gram prior** and a **soft-orthogonality
constraint**.

The point of interest is the global prior. Its operator is *negative semi-definite*,
so the term is concave, and the standard multiplicative update is structurally
self-amplifying — it can increase the objective rather than decrease it. Existing NTD
convergence proofs assume a positive semi-definite regulariser (a graph Laplacian) and
do not apply here. This implementation uses a **damped** update

```
H  <-  (1 - eta) H  +  eta * H_multiplicative
```

for which monotone descent is provable by a direct line-search argument, with no
auxiliary function, for every weighting of the global term.

## Objective

```
min_{H>=0, U_v>=0}   (1/V) sum_v || X_v^T - U_v (Z H)^T ||_F^2
                   + beta  * Tr(H^T M~ H)
                   + gamma * || H^T H - I ||_F^2
```

| symbol | meaning |
|---|---|
| `X_v` | view *v*, shape `(n, d_v)`, column-normalised |
| `Z` | anchor graph `(n, m)`: Gaussian kernel over the 5 nearest k-means anchors, row-normalised |
| `H` | shared factor `(m, k)` on the anchor space |
| `U_v` | per-view factor `(d_v, k)` |
| `B = Z H` | shared embedding `(n, k)`; k-means on `B` gives the partition |
| `M~` | `(cs^T cs)/n - Z^T Z` with `cs` the column sums of `Z` — negative semi-definite |
| `eta` | damping factor, `0.5` throughout |

---

## Install

```bash
git clone https://github.com/dedimti/AG-GLNTD.git
cd AG-GLNTD
pip install -r requirements.txt
```

Python 3.8+. Only NumPy, SciPy, scikit-learn and pandas — no GPU, no deep learning
framework.

## Datasets

The three benchmarks are standard multi-view clustering datasets from the
[`yeqinglee/mvdata`](https://github.com/yeqinglee/mvdata) collection:

| dataset | n | views | clusters |
|---|---|---|---|
| Caltech101-7 | 1474 | 6 | 7 |
| Caltech101-20 | 2386 | 6 | 20 |
| handwritten | 2000 | 6 | 10 |

Put the `.mat` files in a directory and point `MVC_DATA_DIR` at it:

```bash
export MVC_DATA_DIR=/path/to/datasets     # holds Caltech101-7.mat, ...
```

Each `.mat` needs a label variable (`Y`, `gt`, `y`, `label`, `labels` or `truth`) and
a view variable (`X`, `data`, `fea` or `features`). Views may be a cell array or a
single matrix; sparse views are reduced with TruncatedSVD to at most 500 dimensions.

---

## Quick start

```python
import numpy as np
from ag_glntd import ag_glntd, evalB, load_dataset, BEST

views, labels = load_dataset("handwritten")
k = len(np.unique(labels))
m, beta, gamma = BEST["handwritten"]          # (100, 1.0, 10.0)

B = ag_glntd(views, k, m, beta, gamma, seed=100)
acc, nmi, ari = evalB(B, labels, k, seed=100)
print(f"ACC={acc:.4f}  NMI={nmi:.4f}  ARI={ari:.4f}")
```

## Reproducing the paper

```bash
export MVC_DATA_DIR=/path/to/datasets

python run_experiments.py --table 4    # main results, ten seeds
python run_experiments.py --table 7    # component ablation
```

Both write a CSV and skip work already recorded there, so an interrupted run can be
restarted with the same command. Seeds are 100–109 throughout.

Expected output of `--table 4` (mean ± std over ten seeds, %):

| dataset | m | beta | gamma | ACC | NMI |
|---|---|---|---|---|---|
| Caltech101-7 | 200 | 0.1 | 10 | 58.9 ± 2.8 | 45.2 ± 2.2 |
| Caltech101-20 | 200 | 0.1 | 0.01 | 37.4 ± 2.5 | 56.1 ± 2.1 |
| handwritten | 100 | 1.0 | 10 | 91.8 ± 0.6 | 84.9 ± 0.8 |
| Reuters | 50 | 1.0 | 1.0 | 27.6 ± 0.9 | 3.0 ± 1.4 |
| Caltech101-all | 200 | 0.1 | 10 | 13.3 ± 1.7 | 23.2 ± 4.3 |

The last two rows (Reuters, Caltech101-all) are reported for completeness of the
hyperparameter study and to show the model runs at that scale; they are not part of
the baseline comparison (Table 5), which covers only the first three datasets, run
under an identical protocol against every baseline.

Runtime is a few minutes per dataset on a free Colab CPU instance, except
Caltech101-all (~9000 samples), which takes longer.

### A note on Table 7 (ablation)

`--table 7` uses the same anchor construction as `--table 4` (the only one this
codebase implements), so its `full` row reproduces the Table 4 numbers above, not
the `full` row printed in the paper's Table 7. The paper's ablation was run under an
earlier anchor-construction round that predates the full-KMeans stabilisation
described under "Notes on the implementation" below, and that earlier round was not
preserved as a separate configuration; the paper's Table 7 caption discloses this
directly. The relative pattern the ablation is meant to demonstrate — removing the
global term degrades both metrics, removing orthogonality collapses NMI to zero — is
what `--table 7` here reproduces, and it holds under this codebase's single
configuration exactly as it does in the paper. It is the absolute `full`-row numbers
that will differ. `test_smoke.py` checks the pattern, not the absolute numbers, for
this reason.

### Google Colab

```python
!git clone https://github.com/dedimti/AG-GLNTD.git
%cd AG-GLNTD
!pip install -q -r requirements.txt

from google.colab import drive
drive.mount('/content/drive')
%env MVC_DATA_DIR=/content/drive/MyDrive/MVC_Experiments/datasets

!python run_experiments.py --table 4
```

---

## Tests

```bash
python test_smoke.py
```

Runs on synthetic data, so it needs no downloads. It checks that the model runs, and
that the structural claims of the paper actually hold in the code:

- the centred-Gram operator `M~` is negative semi-definite at m = 50, 100, 200
- the total-scatter identity `-Tr(H' M~ H) = ||B||^2 - n ||b_bar||^2`
- removing the orthogonality term collapses the partition to NMI = 0 (Table 7)
- the plain update is monotone at `beta=1` but breaks at `beta=10`, where the damped
  update still holds (Section 4.9)

CI runs this on Python 3.9 and 3.11 on every push.

---

## API

### `ag_glntd(views, k, m, beta, gamma, eta=0.5, seed=0, max_iter=150, use_global=True, use_orth=True, big=False)`

Returns the shared embedding `B = Z H` of shape `(n, k)`.

| argument | meaning |
|---|---|
| `views` | list of `(n, d_v)` arrays, one per view |
| `k` | number of clusters |
| `m` | number of anchors — **the dominant hyperparameter** |
| `beta` | weight of the global centred-Gram prior |
| `gamma` | weight of the soft-orthogonality term |
| `eta` | damping factor; `1.0` recovers the undamped multiplicative update |
| `use_global`, `use_orth` | switch the structural terms off, for ablation |
| `big` | use MiniBatchKMeans for the anchors; set automatically when `n > 5000` |

### `evalB(B, labels, k, seed)`

Runs k-means on `B` and returns `(ACC, NMI, ARI)`. ACC uses Hungarian matching.

### `load_dataset(name, svd_dim=500)`

Reads `$MVC_DATA_DIR/<name>.mat` and returns `(views, labels)`.

### `anchor_full(views, m, seed=0, big=False)`

Builds the anchor graph `Z`. Exposed separately because the anchor construction — not
the factor initialisation — is the dominant source of run-to-run variance.

---

## Notes on the implementation

**NNDSVD initialisation.** Both `H` and each `U_v` are initialised with NNDSVD rather
than random draws. This matters: random initialisation loses several accuracy points
and inflates the variance across seeds.

**Anchor construction.** Anchors are the centroids of a full k-means (`n_init=10`) on
the concatenated views, computed once per run and then held fixed. Each sample is
connected to its 5 nearest anchors with a Gaussian kernel whose bandwidth is the mean
distance to the 5th anchor; rows are then normalised to sum to one. Using
MiniBatchKMeans (`big=True`) is faster but measurably less stable.

**Damping and the choice of beta.** At the cross-validated weights in the table above
(`beta` = 0.1 and 1.0) the plain update `eta=1` happens to be monotone already, and
damping changes little. The damping is what makes larger weights admissible at all:
at `beta >= 10` the plain update increases the objective at roughly half of the
iterations, while the damped update does not. The guarantee is what removes the need
to rediscover a safe threshold for every dataset.

You can check this yourself:

```python
from ag_glntd import ag_glntd, load_dataset
views, labels = load_dataset("handwritten")
B_plain  = ag_glntd(views, 10, 100, beta=10.0, gamma=10.0, eta=1.0, seed=100)
B_damped = ag_glntd(views, 10, 100, beta=10.0, gamma=10.0, eta=0.5, seed=100)
```

**float32.** The implementation runs in single precision, which is what the reported
numbers were produced with. Identities such as `-Tr(H^T M~ H) = ||B||^2 - n||b_bar||^2`
therefore hold to about `1e-4` rather than to machine precision.

---

## Honest scope

AG-GLNTD is not uniformly better than every baseline, and the paper does not claim it
is:

- **handwritten** — leads all six baselines (91.8% against 89.5% for the strongest,
  GNTD), at the lowest variance of any non-deterministic method compared.
- **Caltech101-7** — leads all but plain NTD (58.9% against 63.8%).
- **Caltech101-20** — does not lead; k-means (43.7%) and SFMC (42.3%) are stronger.

The method is designed for data where several views carry genuinely complementary
information about a moderate number of reasonably populated clusters. Where that
assumption fails — weakly complementary sparse views, or a label distribution so
skewed that most clusters hold a handful of samples — it does not apply.

## Repository layout

```
ag_glntd.py          model, anchor construction, loader, metrics
run_experiments.py   ten-seed protocol for Tables 4 and 7
test_smoke.py        structural checks, no dataset needed
demo.ipynb           Colab walkthrough
```

## Provenance

`ag_glntd.py` is recovered verbatim from `AG_GLNTD_experiments.ipynb`, the notebook in
which the model used for the reported results is defined. Only the Colab drive mount
was dropped and `DATA_DIR` made configurable.

## Citation

```bibtex
@article{irawan2026agglntd,
  title   = {AG-GLNTD: A Damped Global--Local Non-negative Tucker Decomposition
             with Guaranteed Convergence for Multi-View Clustering},
  author  = {Irawan, Dedi and Sudarmaji and Samsudin, Imam},
  journal = {Neurocomputing},
  year    = {2026},
  note    = {Under review}
}
```

## Contact

Dedi Irawan — dedimti@ummetro.ac.id

## License

MIT — see [LICENSE](LICENSE).
