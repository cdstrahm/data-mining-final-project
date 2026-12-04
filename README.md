# Restaurant review clustering (CS 6140 / DS 4140 final project)

Chimzi Chuku, Cooper Strahm, John Omar

We cluster ~10,000 Kaggle restaurant reviews with our own k-means (k-means++ seeding + Lloyd's iterations, written in NumPy) to ask: **does the kind of reviewer relate to what people write about, and to what their star rating means?**

**Start with [`FINDINGS.md`](FINDINGS.md)** for the results in plain language.

## Notebooks, in the order to run them

| # | Notebook | What it does | Main result |
|---|---|---|---|
| 1 | [`ReviewCleaning.ipynb`](ReviewCleaning.ipynb) | Cleans the raw CSV and builds one row per reviewer | 9,955 reviews, 7,442 reviewers |
| 2 | [`InitialClusteringExperiment.ipynb`](InitialClusteringExperiment.ipynb) | Our k-means on reviewer behavior and on bag-of-words review text | 5 reviewer types; bag-of-words text clusters are weak (silhouette ~0.01) |
| 3 | [`NextExperiments.ipynb`](NextExperiments.ipynb) | Validates our k-means on simulated data, compares SVD and 4 sentence-embedding models, and cross-tabs reviewer type x text topic | MPNet embeddings (rating direction removed) give the clearest topics; reviewer type is strongly linked to topic |

Each notebook reads and writes paths relative to the repo root, so open them from here. Notebook 1 only needs re-running if the raw data changes; its outputs are already in `data/`.

## Data

| File | Contents |
|---|---|
| `data/Restaurant reviews.csv` | Raw Kaggle "10,000 Restaurant Reviews" file |
| `data/restaurant_reviews_cleaned.csv` | One row per clean review (output of notebook 1) |
| `data/reviewer_features.csv` | One row per reviewer (output of notebook 1) |

## Setup

```
pip install numpy pandas matplotlib scipy scikit-learn jupyter
pip install sentence-transformers wordllama   # only for NextExperiments.ipynb
```

scikit-learn is used only for the stop-word list, the simulated-data generator and scoring (ARI, NMI); all clustering is our own code.

`NextExperiments.ipynb` caches embeddings in `embeddings/*.npy` (about 72 MB, not committed). If that folder is missing the notebook computes them, which takes a few minutes on a Colab GPU but can be very slow on a laptop CPU. Ask a teammate for `embeddings.zip` and unzip it in the repo root to skip that step.
