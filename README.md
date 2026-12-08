# Robust Visual Place Recognition Using Deep Learning and Geometric Feature Matching

**CS 682: Computer Vision | George Mason University**

This project evaluates whether geometric verification can improve **visual place recognition (VPR)** when the camera viewpoint or illumination changes. It combines **ImageNet-pretrained ResNet18** embeddings for initial image retrieval with **ORB feature matching and RANSAC** for top-10 candidate verification. The principal proposed method uses **confidence-gated geometric reranking**.

**Repository status:** Phases 1–4 completed. Results below are exploratory results on the Gardens Point Walking dataset, **not independent blind-test or cross-dataset performance**.

## Key results

The reference gallery is `day_right` (200 images). Queries are `day_left` (200 images, viewpoint change) and `night_right` (200 images, illumination change).

| Method | Daytime Recall@1 | Nighttime Recall@1 |
| --- | ---: | ---: |
| ResNet18 cosine-similarity baseline | 79.0% | 50.0% |
| Fixed-weight hybrid | 35.5% | 25.0% |
| Initial adaptive hybrid (before scoring correction) | 42.5% | 43.5% |
| **Corrected confidence-gated hybrid (primary method)** | **84.5%** | **52.0%** |
| Phase 4 development-selected variant (exploratory) | 86.0% | 52.5% |

The **primary corrected method** improves Recall@1 by **5.5 percentage points during daytime** and **2.0 points at night** relative to ResNet18. It uses a minimum of **8 RANSAC inliers**. Phase 4's more permissive 4-inlier setting has higher *full-dataset* scores but performs worse on the retrospective evaluation subset, so it is presented as a sensitivity-analysis variant, **not** as a replacement for the primary method.

### Complete retrieval metrics for the primary method

| Metric | Daytime baseline | Daytime hybrid | Nighttime baseline | Nighttime hybrid |
| --- | ---: | ---: | ---: | ---: |
| Recall@1 | 79.0% | **84.5%** | 50.0% | **52.0%** |
| Recall@5 | 95.0% | **97.0%** | 78.0% | 78.0% |
| Recall@10 | 99.0% | 99.0% | 85.0% | 85.0% |

Recall@10 is unchanged because geometric verification **reranks the original top-10 candidates**; it cannot add candidates that ResNet18 did not retrieve.

![Comparison of all retrieval methods](results/phase4_comparison.png)

## Dataset and evaluation

The [Gardens Point Walking dataset](https://huggingface.co/datasets/medwa126/GardensPointWalking) contains three sequences:

| Sequence | Role | Images | Resolution |
| --- | --- | ---: | --- |
| `day_right` | Reference gallery | 200 | 960 × 540 |
| `day_left` | Daytime viewpoint-change queries | 200 | 960 × 540 |
| `night_right` | Day-to-night illumination-change queries | 200 | 640 × 360 |

An image is counted as a correct match if its reference frame index is within **±2** of the query index. This is an **approximate frame-correspondence evaluation protocol**, not verified GPS ground truth.

![Corresponding samples across the three sequences](results/dataset_comparison.png)

## Method

1. **Deep retrieval:** Remove ResNet18's final classification layer, extract a **512-dimensional feature vector** for each image, L2-normalize it, and rank references by cosine similarity. ResNet18 is **pretrained; this project does not train or fine-tune it**.
2. **Candidate selection:** Retain the top **10** ResNet18 reference candidates for each query.
3. **Local matching:** Extract up to **1,000 ORB features** per image (images resized to a maximum width of 640), match binary descriptors using **Hamming distance**, and filter with Lowe's ratio test (threshold **0.75**).
4. **Geometric verification:** Run homography estimation with **RANSAC** (3-pixel reprojection threshold), recording inlier counts and ratios. A homography is a matching heuristic for these scenes, not proof of identity.
5. **Confidence-gated reranking:** Retain the deep score for unreliable candidates and add a small geometric-confidence bonus only when the candidate has **at least 8 inliers** and an **inlier ratio of at least 0.2**.

The primary corrected score is

```text
deep = clip((cosine_similarity + 1) / 2, 0, 1)
confidence = min(inliers / 30, 1) * inlier_ratio
reliable = (inliers >= 8) and (inlier_ratio >= 0.2)
final_score = deep + 0.05 * confidence if reliable else deep
```

The earlier fixed-weight comparison used `0.7 * deep + 0.3 * inlier_ratio`. A first adaptive version also used weighted averaging for reliable pairs; that design could unintentionally penalize otherwise good candidates and was corrected.

## Project phases

### Phase 1: Dataset collection and validation

- `download_data.py`: Downloaded the three dataset sequences from Hugging Face.
- `validate_dataset.py`: Checked all 600 images for expected naming, counts, decodability, and dimensions; produced a visual correspondence sheet.
- Outputs: `results/dataset_validation.json`, `results/dataset_comparison.png`.

**Result:** All 600 images passed integrity checks.

### Phase 2: Deep retrieval baseline

- `src/deep_features.py`: ImageNet-pretrained ResNet18 feature extraction using the network's 512D representation.
- `run_retrieval.py`: Cosine-similarity ranking and Recall@1/5/10 evaluation.
- Outputs: `results/phase2_metrics.json`, `results/phase2_examples.png`, plus the **local-only** embedding cache `results/phase2_embeddings.npz`.

**Result:** 79.0% daytime and 50.0% nighttime Recall@1.

### Phase 3: ORB/RANSAC and hybrid reranking

- `src/orb_geometry.py`: ORB descriptors, ratio-test matching, and RANSAC verification.
- `run_phase3.py`: Original fixed-weight and initial adaptive scoring experiments (retained for comparison).
- `run_phase3_corrected.py`: Corrected confidence-gated geometric bonus.
- `test_scoring.py`: Unit tests of scoring behavior.
- Outputs: `results/phase3_metrics.json`, `results/phase3_corrected_metrics.json`, `results/phase3_corrected_predictions.csv`, and example images.

**Result:** The corrected hybrid reached **84.5% daytime** and **52.0% nighttime Recall@1**. Across top-10 candidate pairs, **43.7%** of daytime pairs passed the geometric reliability thresholds versus only **4.45%** of nighttime pairs, illustrating why ORB/RANSAC is much less useful under strong illumination changes.

### Phase 4: Sensitivity and failure analysis

- `run_phase4.py` computes ORB/RANSAC verification once (with a **local-only geometry cache**) and evaluates **72** fusion configurations:
  - Geometric bonuses: `0, 0.01, 0.025, 0.05, 0.075, 0.10`
  - Minimum inlier counts: `4, 8, 12, 20`
  - Minimum inlier ratios: `0.1, 0.2, 0.3`
- `test_phase4.py` validates the evaluation logic.
- For each query sequence, indices **0–99** are used for development-time selection and **100–199** for retrospective evaluation.

**Development-selected setting:** bonus `0.05`, minimum **4** inliers, ratio `0.2`.

| Retrospective evaluation Recall@1 | Daytime | Nighttime |
| --- | ---: | ---: |
| ResNet18 baseline | 70% | 43% |
| **Phase 3 primary adaptive hybrid (8 inliers)** | **85%** | **47%** |
| Phase 4 development-selected variant (4 inliers) | 84% | 45% |

The more conservative **8-inlier primary method** performed better on the retrospective evaluation subset. This is an analysis of robustness, **not an untouched test set**, because full-dataset results had already been inspected during earlier development.

**Top-1 prediction transitions, primary hybrid vs. ResNet18:**

| Outcome | Daytime queries | Nighttime queries |
| --- | ---: | ---: |
| Baseline wrong → hybrid correct | 20 | 5 |
| Baseline correct → hybrid wrong | 9 | 1 |
| Both correct | 149 | 99 |
| Both wrong | 22 | 95 |

![Examples of corrected, degraded, and unresolved retrievals](results/phase4_failure_cases.png)

Outputs: `results/phase4_summary.json`, `results/phase4_parameter_sensitivity.csv`, `results/phase4_failure_cases.csv`, `results/phase4_comparison.png`, `results/phase4_bonus_sensitivity.png`, and `results/phase4_failure_cases.png`. See [PHASE4_README.md](PHASE4_README.md) for the detailed experiment design.

## Setup and reproduction

Requires a Python environment with the packages listed below (PyTorch, torchvision, OpenCV, NumPy, Pillow, matplotlib, and Hugging Face Hub).

```bash
git clone https://github.com/karthik961/visual-place-recognition.git
cd visual-place-recognition

python -m pip install -r requirements.txt
python -m pip install -r requirements_phase2.txt
python -m pip install -r requirements_phase3.txt
python -m pip install -r requirements_phase4.txt

# Download and verify the 600-image dataset
python download_data.py
python validate_dataset.py

# Extract pretrained ResNet18 embeddings (creates a local .npz cache)
python run_retrieval.py

# Confirm scoring and evaluation logic
python -m unittest test_scoring.py test_phase4.py -v

# Reproduce the main hybrid retrieval results
python run_phase3_corrected.py

# Run Phase 4 analysis (may reuse the local geometry cache)
python run_phase4.py
```

The code also supports explicit `--data-dir` paths for alternative local dataset locations. The `data/` directory, `*.npz` caches, and pretrained model weights are intentionally excluded by `.gitignore`. The initial ResNet18 run may download pretrained weights.

## Repository structure

```text
.
├── README.md
├── PHASE4_README.md
├── download_data.py
├── validate_dataset.py
├── run_retrieval.py
├── run_phase3.py
├── run_phase3_corrected.py
├── run_phase4.py
├── test_scoring.py
├── test_phase4.py
├── requirements.txt
├── requirements_phase2.txt
├── requirements_phase3.txt
├── requirements_phase4.txt
├── src/
│   ├── deep_features.py
│   └── orb_geometry.py
├── results/                 # committed metrics, plots, example images
└── data/GardensPoint/       # downloaded locally; not committed
```

## Limitations

- The **±2-frame** correctness rule approximates place correspondence and does not establish exact location identity.
- Evaluation uses **one route** and a common **200-image reference gallery**; the current results do not establish performance on unseen environments.
- The Phase 4 split is **retrospective, not blind**, since development had already considered results from all 400 queries.
- Strong day-to-night appearance changes degrade ORB matching; only a small fraction of nighttime candidate pairs pass the reliability gate.
- RANSAC homography support is a geometric-consistency heuristic for nonplanar real-world scenes.
- The reported geometric matching time **excludes ResNet18 embedding extraction** and is not complete end-to-end latency.

## Conclusion

The experiments show that **confidence-gated local geometric verification can improve pretrained deep-feature retrieval** on the Gardens Point Walking dataset. The primary hybrid increases Recall@1 from **79.0% to 84.5%** in daytime and from **50.0% to 52.0%** at night. Fixed-weight fusion performs worse, and weak nighttime geometry limits further gains. Independent-dataset validation remains future work.
