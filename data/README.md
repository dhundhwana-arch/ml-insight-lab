# Data Directory

## Raw Dataset Source

ML INSIGHT LAB uses the **UCI Wine Recognition Dataset**, loaded directly via Scikit-learn (`sklearn.datasets.load_wine(as_frame=True)`), eliminating external download fragility and guaranteeing checksum consistency.

- **Samples:** 178
- **Features:** 13 continuous physicochemical attributes
- **Target:** 3 wine cultivar classes (`class_0`, `class_1`, `class_2`)

## Processed Data (`data/processed/`)

When `python3 -m src.train` executes, it writes the stratified 80/20 splits to:

- `data/processed/wine_train.csv` (142 rows, 14 columns including `target`)
- `data/processed/wine_test.csv` (36 rows, 14 columns including `target`)

These files are generated for inspection and reproducibility; preprocessing (`StandardScaler`) is **not** pre-applied to them on disk because scaling is fitted dynamically inside the Scikit-learn `Pipeline` during training.
