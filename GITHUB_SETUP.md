# GitHub repository setup

This file is not part of the codebase; it is a copy-paste reference for configuring
the repository page on GitHub (Settings → General, and the gear icon next to "About"
on the repo homepage). Delete this file, or keep it out of the published tree, once
the repository is configured — it is not needed at runtime.

## Repository name

    AG-GLNTD

## Short description (for the "About" field, GitHub's field is plain text, ~350 char max)

    Damped multiplicative-update non-negative Tucker decomposition with a provable
    monotone-convergence guarantee for multi-view clustering. Reference implementation
    for the manuscript submitted to Neurocomputing (Elsevier).

## Website field (optional, "About" section)

    https://github.com/dedimti/AG-GLNTD/blob/main/demo.ipynb

(Or leave blank, or point to the eventual DOI / ScienceDirect link once the article
is published.)

## Topics / tags

GitHub topics are lower-case, hyphenated, no spaces. Suggested set (paste one at a
time into the "Topics" field on the repo homepage):

    multi-view-clustering
    tensor-decomposition
    non-negative-tucker-decomposition
    tucker-decomposition
    non-negative-matrix-factorization
    clustering
    anchor-graph
    multiplicative-update
    convergence-analysis
    machine-learning
    unsupervised-learning
    python
    numpy
    scikit-learn
    neurocomputing
    reproducible-research

Sixteen is above GitHub's practical display limit; a good working set of ~8-10 is:

    multi-view-clustering, tensor-decomposition, non-negative-tucker-decomposition,
    anchor-graph, convergence-analysis, clustering, unsupervised-learning, python,
    reproducible-research, neurocomputing

## Suggested repo settings

- **Visibility**: Public (required for the manuscript's data-availability statement
  and GitHub link in Table/Section references to resolve for reviewers and readers).
- **Default branch**: `main`.
- **Features**: enable Issues (for reproducibility questions), disable Wiki/Projects
  unless you plan to use them, enable "Discussions" only if you want a Q&A forum.
- **License**: already declared via `LICENSE` (MIT) — GitHub will auto-detect and
  display the license badge once pushed.
- **Citation**: `CITATION.cff` is included — GitHub will automatically show a
  "Cite this repository" button on the repo sidebar once it is pushed to `main`.
- **Branch protection** (optional, if you want CI to gate merges): require the
  `tests` workflow (`.github/workflows/tests.yml`) to pass before merging to `main`.

## First-push checklist

```bash
git init
git add .
git commit -m "Initial public release: AG-GLNTD reference implementation"
git branch -M main
git remote add origin https://github.com/dedimti/AG-GLNTD.git
git push -u origin main
```

After pushing, set the description and topics above via the repo homepage gear icon,
then verify the "tests" badge in `README.md` turns green (Actions tab) and the
"Open in Colab" badge opens `demo.ipynb` correctly.
