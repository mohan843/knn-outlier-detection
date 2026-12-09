# k-Nearest-Neighbor Outlier Detection

A dependency-free anomaly-detection mini-project that scores observations by their average distance to the k nearest neighbors. Points in sparse local regions receive higher scores and can be flagged as outliers using a configurable contamination rate.

## Overview

Local distance methods are useful when an observation is unusual relative to its neighborhood. This project implements the core kNN outlier score directly with Euclidean distance, then selects the highest-scoring observations as anomalies.

## Problem statement

Given numeric observations without labels, identify points that are far from their nearest neighbors and report an interpretable anomaly score.

## Features

- Average k-nearest-neighbor distance scoring.
- Configurable neighborhood size.
- Contamination-based threshold selection.
- Deterministic tie handling.
- CSV input, CLI output, sample data, and unit tests.
- Standard library only; no external services or model downloads.

## Technology stack

- Python 3.10+
- Unsupervised anomaly detection
- k-nearest-neighbor distance scoring
- Euclidean geometry
- Python `csv`, `math`, and `argparse`

## Installation

```bash
git clone https://github.com/mohan843/knn-outlier-detection.git
cd knn-outlier-detection
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

No third-party dependencies are required.

## Input format

The CSV must contain an `id` column and numeric feature columns named `x` and `y`:

```csv
id,x,y
p1,0.0,0.2
p2,0.3,-0.1
```

## Execution

```bash
python knn_outlier.py data/points.csv --k 3 --contamination 0.2
```

## Sample output

```text
k=3 | contamination=20%
  p1: score=0.3021, outlier=no
  p2: score=0.3411, outlier=no
  p9: score=6.2498, outlier=yes
  p10: score=5.5789, outlier=yes
```

The exact scores depend on the data and chosen k.

## Testing

```bash
python -m unittest discover -s tests -v
```

## How it works

For each point, the algorithm computes distances to every other point, keeps the k smallest distances, and averages them. A larger score means the point is farther from its local neighborhood. The contamination parameter determines how many of the highest scores are labeled as outliers.

## Limitations and responsible use

Distance-based scores depend on feature scaling, the choice of k, and the contamination estimate. The direct implementation requires quadratic distance computation and is intended for small datasets. An outlier flag is a prompt for review, not proof of fraud, error, or harmful behavior.

## Future improvements

- Add feature standardization and alternative distance metrics.
- Support arbitrary-dimensional feature columns.
- Add local reachability density and LOF scoring.
- Provide score distributions and threshold plots.
- Add approximate nearest-neighbor indexing for larger datasets.
