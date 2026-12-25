# EDA Report — CKD Combined V1 (10,400 Records)

- **Dataset:** `machine_learning/ckd/dataset/kidney_disease_dataset_10400.csv`
- **Shape:** `10400` rows × `25` columns (`24` predictors + `classification`, `id` already excluded)
- **Target Distribution:** `ckd` = `6500` (62.5%), `notckd` = `3900` (37.5%)
- **Duplicates:** Exact = `0`, Feature-only = `0`
- **Provenance Check:** `400` of 400 original UCI CKD rows match verbatim inside `10,400` (`158` complete-row matches).

## Top Missing-Value Columns

| Feature | Missing Count | Missing % |
|---|---:|---:|
| rbc | 3899 | 37.49% |
| rc | 3479 | 33.45% |
| wc | 2723 | 26.18% |
| pot | 2328 | 22.38% |
| sod | 2284 | 21.96% |
| pcv | 1857 | 17.86% |
| pc | 1700 | 16.35% |
| hemo | 1350 | 12.98% |
| su | 1288 | 12.38% |
| al | 1202 | 11.56% |
