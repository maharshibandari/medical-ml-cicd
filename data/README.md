# Data

`wdbc.data` is the Breast Cancer Wisconsin (Diagnostic) dataset from the UCI Machine
Learning Repository, bundled here unchanged so the project runs offline.

- Source: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- Original donor: Dr. William H. Wolberg, University of Wisconsin Hospitals
- Rows: 569 (212 malignant, 357 benign). No missing values.
- Columns: `id`, `diagnosis` (`M` or `B`), then 30 numeric features: for each of
  radius, texture, perimeter, area, smoothness, compactness, concavity, concave points,
  symmetry and fractal dimension, the mean, the standard error and the worst value.

The file is used as-is. `medml/data.py` names the 30 feature columns and encodes
`M` as 1 and `B` as 0.
