# Brain Bleed Detection on Head CT

A convolutional neural network that looks at a single head CT slice and predicts, with six independent yes/no outputs, whether the slice shows an intracranial bleed (`any`) and which of five subtypes it is: epidural, intraparenchymal, intraventricular, subarachnoid and subdural.


## Results at a glance

Evaluated on **held-out test patients** that were never used for training or for choosing the checkpoint.

| Label | Test positive slices | AUC | 95% CI |
|---|---:|---:|---|
| any | 3,324 | **0.964** | 0.959 – 0.968 |
| epidural | 237 | **0.859** | 0.794 – 0.913 |
| intraparenchymal | 934 | **0.961** | 0.952 – 0.969 |
| intraventricular | 771 | **0.978** | 0.971 – 0.984 |
| subarachnoid | 1,107 | **0.916** | 0.902 – 0.929 |
| subdural | 1,476 | **0.933** | 0.920 – 0.942 |

Mean AUC over the six outputs is about 0.935. Confidence intervals come from a bootstrap that resamples **patients**, not slices (200 resamples).

![ROC curves on held-out test patients](results/test_roc_curves.png)

### Operating points

The default 0.5 threshold, and a second threshold chosen on the **validation** half to reach about 90% sensitivity and then applied unchanged to the test half.

| Label | Sens @0.5 | Spec @0.5 | Sens @val-90 | Spec @val-90 | Est. PPV at natural prevalence* |
|---|---:|---:|---:|---:|---:|
| any | 0.878 | 0.932 | 0.879 | 0.932 | 0.69 |
| epidural | 0.224 | 0.982 | 0.852 | 0.704 | 0.01 |
| intraparenchymal | 0.815 | 0.958 | 0.898 | 0.885 | 0.28 |
| intraventricular | 0.838 | 0.975 | 0.904 | 0.951 | 0.40 |
| subarachnoid | 0.708 | 0.933 | 0.893 | 0.739 | 0.15 |
| subdural | 0.738 | 0.926 | 0.902 | 0.808 | 0.24 |

\*A back-of-envelope estimate, not a measurement. It takes the sensitivity and specificity above and recomputes the positive predictive value at the label's prevalence in the full RSNA label file (any 14.3%, epidural 0.42%, intraparenchymal 4.8%, intraventricular 3.5%, subarachnoid 4.7%, subdural 6.3%). It assumes the same mix of cases, so treat it as an illustration of why rare labels such as epidural are hard to flag usefully, not as a clinical figure.

Log loss is not reported for the test set. The evaluation sample is about 50% bleed and the loss uses class weights, so predicted probabilities are not calibrated to real-world rates. AUC, sensitivity and specificity do not depend on prevalence; average precision, log loss and PPV do.

## Dataset

[RSNA Intracranial Hemorrhage Detection](https://www.kaggle.com/c/rsna-intracranial-hemorrhage-detection): head CT exams from four research institutions, labelled slice by slice by volunteer expert radiologists. The training label file covers 752,803 slices (one DICOM file per slice).

**Licence:** the data is for non-commercial research and education only and may not be redistributed. **This repository contains no images, DICOM files or preprocessed arrays.** To reproduce the work you need your own Kaggle account and must accept the competition rules to download the data.

Citation: Flanders AE, et al. *Construction of a Machine Learning Dataset through Collaboration: The RSNA 2019 Brain CT Hemorrhage Challenge.* Radiology: Artificial Intelligence, 2020.

## Method

### 1. Labels
The label file has one row per (image, subtype). I split each ID into image and subtype, dropped duplicate rows, and pivoted to one row per image with six columns in a fixed order (`any` first).

### 2. Subset
The full set is too large for a free GPU, so I built a 70,000-slice subset from 17,340 patients:
- all 3,145 epidural slices (the rarest label, 0.42% of the data),
- more bleed slices up to 35,000 slices with `any = 1`,
- 35,000 slices with no bleed.

Keeping every epidural slice gives that label enough positives to evaluate, at the cost of a sample that is about 50% bleed instead of the natural 14%. 335 slices were completely empty (air only, all labels 0) and were dropped, leaving 69,664.

### 3. Patient-level split
Neighbouring slices of one scan are nearly identical, so splitting by slice would leak information. Patient IDs were read from the DICOM headers and everything was split with `GroupShuffleSplit`:
- 80% of patients for **training** (55,887 slices),
- the remaining 20% split 50/50 by patient into a **validation** half (used only to pick the epoch and the threshold) and a **test** half (used once at the end).

The code checks that no patient appears in more than one of the three sets.

### 4. Preprocessing
Each slice is converted to Hounsfield units (`pixel × RescaleSlope + RescaleIntercept`), then three contrast windows are stacked as the three colour channels:

| Channel | Window level / width (HU) |
|---|---|
| 1 | brain, 40 / 80 |
| 2 | blood, 80 / 200 |
| 3 | soft tissue, 40 / 380 |

The result is resized to 224 × 224 and cached as `uint8` so training does not re-read DICOM files every epoch. Using three windows matters because some bleeds are almost invisible in a single default window, and it also gives the 3 channels a pretrained CNN expects.

### 5. Model and training
- ResNet-18 pretrained on ImageNet, final layer replaced with 6 outputs.
- Six independent sigmoid outputs with binary cross-entropy (a slice can have several bleed types at once, so softmax is wrong here).
- Class weights `pos_weight = sqrt(negatives / positives)` per output.
- AdamW, learning rate 5e-4 with a one-cycle schedule, weight decay 1e-4, batch size 64, 6 epochs, mixed precision, random horizontal flips.
- The checkpoint from **epoch 5** was kept, chosen by mean AUC on the validation half. Training took about 70 seconds per epoch on a Kaggle Tesla T4.

### 6. Evaluation
AUC with patient-level bootstrap confidence intervals, sensitivity and specificity at two thresholds, average precision, and an estimate of precision at natural prevalence (see above). Results are in [`results/test_results.csv`](results/test_results.csv).

## Interpretation

- `any` is the easiest output, and intraventricular and intraparenchymal bleeds are the best subtypes. Subarachnoid and subdural bleeds are weaker, plausibly because they are thin and spread along the brain surface and are harder to judge on one slice.
- Epidural is the weakest and least certain result: only 237 test positives, so the AUC interval is wide (0.794 to 0.913). At the default threshold the model catches only 22% of epidural slices, and at a threshold giving about 85% sensitivity most alarms would be false at real-world prevalence.
- An earlier run with a single validation split gave very similar numbers (mean AUC about 0.94), so the validation results were only slightly optimistic.

### Grad-CAM
I used Grad-CAM on the last ResNet block to check where the model gets its evidence. The images are not included here because they contain data from the RSNA set. In summary:
- Most heatmaps fall inside the head and on or near abnormal-looking regions, and none locked onto the scanner table, text or image corners.
- The maps are coarse by construction (a 7 × 7 feature map stretched to 224 × 224), and several are broad or diffuse. One example with heavy streak artifacts spread its heat along the streaks, which suggests artifacts can influence the model.
- A missed bleed gives a blank map because the gradient is near zero at very low probability.

Grad-CAM shows where the model's evidence comes from. It does not show where a bleed is, and I did not validate it against radiologist outlines.

## Limitations

- **Single 2D slices.** The model has no 3D context, although radiologists scroll through neighbouring slices.
- **Same-source test set.** Test patients come from the same dataset and institutions as the training data, so this is not external validation.
- **Sampled prevalence.** The evaluation sample is about 50% bleed, so precision-type metrics are not comparable with real scans.
- **Weighted probabilities.** Class weights and the sampling shift the output probabilities, so they should not be read as true likelihoods. Thresholds were set on validation data.
- **Small rare-class counts.** Epidural results rest on few examples.
- **Subset only.** About 9% of the available slices were used, and there was no hyperparameter search or ensembling.
- **No clinical review.** Nothing here was checked by a radiologist.

## Next steps

- Feed neighbouring slices (previous, current, next) as the three channels, or use a small 3D or slice-sequence model, and aggregate predictions per patient.
- Try larger backbones and more patients.
- Calibrate the probabilities and evaluate at natural prevalence.
- Check Grad-CAM against radiologist-drawn regions where such annotations exist.

## Repository contents

| Path | What it is |
|---|---|
| `notebooks/hemorrhage-detection.ipynb` | Data preparation: labels, patient IDs, patient-level split, HU conversion, windowing and caching |
| `notebooks/train-hemorrhage-detection.ipynb` | Model training |
| `notebooks/test-hemorrhage-detection.ipynb` | Held-out test evaluation |
| `results/test_results.csv` | Test metrics for all six outputs |
| `results/test_roc_curves.png` | ROC curves on the test patients |

## How to reproduce

1. Create a Kaggle account and accept the rules on the [competition page](https://www.kaggle.com/c/rsna-intracranial-hemorrhage-detection).
2. Run the data-preparation notebook in a Kaggle notebook with the competition data attached and the accelerator set to **None**. Save its output (the cache is about 10.5 GB).
3. Run the training notebook with a **GPU** accelerator and **Internet on** (needed to download the pretrained ResNet weights), with the data-preparation notebook's output attached as an input.
4. Run the test notebook once, with no further tuning.

Libraries: PyTorch, torchvision, pydicom, OpenCV, scikit-learn, pandas, NumPy and Matplotlib.

## Author

Saadhana ([@saadhana4](https://github.com/saadhana4))
