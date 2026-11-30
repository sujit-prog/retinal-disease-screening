# Dataset Notes

## Dataset Name

Eye Disease Image Dataset (original, non-augmented version)

## Authors

Shayla Sharmin, Mohammad Riadur Rashid, Tania Khatun, Md Zahid Hasan,
Mohammad Shorif Uddin, and Marzia.

## Publication

"A dataset of color fundus images for the detection and classification of eye
diseases", Data in Brief, vol. 57, Art. no. 110979, December 2024
(published online 4 October 2024).

## DOI / Link

- Paper: https://doi.org/10.1016/j.dib.2024.110979
- Dataset record: Mendeley Data, Version 1, published 2 April 2024,
  DOI 10.17632/s9bfhswzjb.1,
  contributors: Mohammad Riadur Rashid, Shayla Sharmin, Tania Khatun,
  Md Zahid Hasan, Mohammad Shorif Uddin.

## Licence

- Dataset record: CC BY 4.0
- Journal article: CC BY-NC 4.0
Both licences allow non-commercial student research use.

## Source Hospitals

Anawara Hamida Eye Hospital and B.N.S.B. Zahurul Haque Eye Hospital,
both located in Faridpur, Bangladesh.

## Cameras Used

Topcon TL-211 and Topcon TRC-50DX fundus cameras.

## Whole Dataset

5,335 original images across 10 disease classes. Labels were assigned with
the help of domain experts. Limitations: images come from two hospitals in
one geographic region and represent a single ethnic group.

## Classes Used and Image Counts

We use only three of the ten available classes:

| Class                 | Raw count | After cleaning |
|-----------------------|-----------|----------------|
| Healthy               | 1,024     | 1,006          |
| Myopia                | 500       | 478            |
| Retinitis Pigmentosa  | 139       | 135            |
| **Total**             | **1,663** | **1,619**      |

### Cleaning Details

`src/preprocessing/build_splits.py` applies the following checks before
creating `splits/index.csv`:

- **Unreadable files:** 0 removed (all images decoded successfully with
  OpenCV).
- **Conflicting cross-class duplicates:** 22 duplicate sets identified by
  perceptual hash (phash). All 22 sets were cross-class conflicts:
  19 Healthy/Myopia pairs and 3 Myopia/Retinitis_Pigmentosa pairs.
  Both copies in each set were removed, accounting for the 44 images dropped
  (1,663 - 44 = 1,619).
- **Within-class duplicates:** 0 (no image appeared more than once inside
  the same class).

The cleaning is deterministic: re-running `build_splits.py` produces an
identical `splits/index.csv` (confirmed with `git diff --stat
splits/index.csv` after a re-run; no changes were shown).

## Train / Val / Test Splits

Stratified 70/15/15 split applied independently within each class:

| Class                | Train | Val | Test |
|----------------------|-------|-----|------|
| Healthy              | 704   | 151 | 151  |
| Myopia               | 335   | 71  | 72   |
| Retinitis Pigmentosa | 94    | 21  | 20   |
| **Total**            | 1,133 | 243 | 243  |

## How the Data Was Obtained

The original (not augmented) version of the dataset was downloaded from the
Mendeley Data record (DOI 10.17632/s9bfhswzjb.1). The three class folders
used in this project were shared between both development laptops. The
`data/` directory is git-ignored and must be set up locally on each machine.
