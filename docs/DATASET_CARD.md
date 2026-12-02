# NeuroScan — Dataset Card

**Status:** Preliminary; source licensing and provenance remain open.  
**Primary task:** Four-class MRI image classification.

## 1. Dataset inventory

| Dataset | Split | Count |
|---|---:|---:|
| Multiclass | Training | 5,600 |
| Multiclass | Testing | 1,600 |
| Binary auxiliary | Combined | 253 |
| **Total** | | **7,453** |

The multiclass training set contains 1,400 images per class. The test set contains 400 images per class.

Canonical four-class order:
1. glioma
2. meningioma
3. notumor
4. pituitary

## 2. Integrity observations

- Basic Pillow decode succeeded for all 7,453 images in the original audit.
- Exact duplicate analysis identified 222 groups.
- The deeper audit identified 57 cross-dataset groups linking multiclass training `notumor` images and binary `no` images.
- No exact-hash overlap was identified between the multiclass train and test splits.
- Exact hashes do not detect near-duplicates.
- No patient-level identifiers or patient-level split evidence were available.

## 3. Use policy

The multiclass dataset is the primary candidate for model training and evaluation. The binary dataset is auxiliary and must not be mixed into primary training/evaluation. Its provenance, label compatibility and relationship to the multiclass data require further verification.

## 4. Limitations

The dataset's clinical representativeness, acquisition diversity, patient independence, source licensing and redistribution permission have not been established. Balanced class counts do not establish real-world prevalence or generalization.

## 5. Preprocessing

Current engineering defaults include RGB conversion, 224×224 output, ImageNet normalization and configurable training-only augmentation. These settings are not yet validated as optimal MRI-domain preprocessing choices. Evaluation transformations must remain deterministic.

## 6. Governance

Do not commit the image dataset or identifiable patient data to Git. Preserve source attribution and licensing evidence before public redistribution or hosted demonstrations.
