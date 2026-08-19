Place your dataset CSV files here:

- `attributes_cleaned_dropna.csv` — SDSS tabular features (35 columns)
- `class28_merged_data.csv` — labels with OBJID / asset_id mapping

For 5-class or 8-class settings, use the corresponding merged CSV and pass `--merged` / `--num-classes` to the training script.

Galaxy images are stored separately; set `FGMLC_IMAGES_DIR` or pass `--images`.
