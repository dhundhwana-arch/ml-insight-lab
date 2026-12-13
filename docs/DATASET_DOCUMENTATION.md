# Dataset Documentation

## Source & Provenance

- **Name:** UCI Wine Recognition Dataset
- **Loader:** `sklearn.datasets.load_wine(as_frame=True)`
- **Original Authors:** M. Forina, R. Leardi, C. Armanino, S. Lanteri (Institute of Pharmaceutical and Food Analysis and Technologies, Genoa, Italy)
- **Samples:** 178 | **Features:** 13 | **Missing Values:** 0

## Target Class Distribution

| Class Index | Target Name | Sample Count | Share |
| :---: | :--- | :---: | :---: |
| `0` | `class_0` (Cultivar 1) | 59 | 33.1% |
| `1` | `class_1` (Cultivar 2) | 71 | 39.9% |
| `2` | `class_2` (Cultivar 3) | 48 | 27.0% |

## Feature Dictionary

| # | Feature Name | Description |
| :---: | :--- | :--- |
| 1 | `alcohol` | Alcohol percentage (% vol) |
| 2 | `malic_acid` | Malic acid concentration (g/L) |
| 3 | `ash` | Ash content (g/L) |
| 4 | `alcalinity_of_ash` | Alkalinity of ash |
| 5 | `magnesium` | Magnesium concentration (mg/L) |
| 6 | `total_phenols` | Total phenolic compounds |
| 7 | `flavanoids` | Flavanoid phenolic compounds |
| 8 | `nonflavanoid_phenols` | Non-flavanoid phenolic compounds |
| 9 | `proanthocyanins` | Proanthocyanin concentration |
| 10 | `color_intensity` | Optical color intensity |
| 11 | `hue` | Hue ratio |
| 12 | `od280/od315_of_diluted_wines` | Protein/absorbance ratio of diluted wines |
| 13 | `proline` | Proline amino acid concentration (mg/L) |
