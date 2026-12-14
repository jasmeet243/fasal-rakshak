# FasalRakshak – Crop Disease Detection for Real Fields
*Computer Vision project report*

## 1. Abstract
Most crop-disease detectors are trained and tested on clean, studio-style PlantVillage photographs and report 95–99 % accuracy, yet fail on photos taken in a farm. **FasalRakshak** (Hindi: *crop protector*) is a leaf-disease system designed around that gap. It combines (i) a **field-condition simulator** used as training augmentation, (ii) **Grad-CAM** explanations, (iii) a **classical-CV severity estimator** (damaged-area %), (iv) an **"I am not sure" detector**, (v) **bilingual (Hindi/English) treatment advice with weather-based spread risk**, (vi) a **plant diary** that tells whether a disease is spreading, and (vii) an **offline ONNX** model. On 19 classes (tomato, potato, bell pepper, maize) a MobileNetV3-Large reaches **96.5%** on lab test photos and **86.8%** on field-simulated photos, where an identical model trained without the simulator drops from 97.1% to **45.8%**.

## 2. Problem statement and motivation
Crop diseases cause large yield losses, and smallholder farmers often cannot reach an expert quickly. Phone-based diagnosis is attractive, but published systems usually (a) evaluate only on lab-quality images, (b) give a bare label without explanation, severity or action, (c) always answer even when the photo is not a leaf, and (d) ignore language and connectivity. This project targets those four weaknesses.

## 3. Objectives
1. Build a leaf-disease classifier that stays accurate on field-style photos.
2. Make predictions explainable (where did the model look?).
3. Estimate disease severity with classical computer-vision techniques.
4. Refuse or hedge when it should (non-leaf / ambiguous photos).
5. Deliver actionable, bilingual advice, and run offline.

## 4. Dataset
PlantVillage (Hughes & Salathé, 2015) colour images, 19 classes, 160 images per class (3 032 images): 2122 train / 454 validation / 456 test (stratified, seed 0). Classes: Tomato (bacterial spot, early blight, late blight, leaf mold, Septoria leaf spot, spider mites, target spot, yellow-leaf-curl virus, mosaic virus, healthy), Potato (early blight, late blight, healthy), Bell pepper (bacterial spot, healthy), Maize (gray leaf spot, common rust, northern leaf blight, healthy).

## 5. Methodology

### 5.1 Classifier
MobileNetV3-Large (Howard et al., 2019), ImageNet-pretrained, new 19-way head (4.2 M parameters). Training: AdamW, one-cycle LR (peak 1e-3), label smoothing 0.1, batch 32, 224×224 input, 8 epochs on CPU. Standard augmentation: random resized crop, flips, brightness/contrast/saturation jitter.

### 5.2 Field-condition simulator (main novelty)
PlantVillage leaves lie on a plain sheet under studio light. The simulator (`field_aug.py`) (1) cuts the leaf out with classical segmentation, (2) applies a random rotation/scale, (3) composites it onto a procedurally generated background (soil, grass, straw, gravel, mulch, shaded undergrowth), (4) adds a cast shadow, (5) adds uneven sunlight, exposure and white-balance drift, (6) occasionally occludes the frame with other leaves, and (7) adds defocus/motion blur, sensor noise and JPEG artefacts. It is applied to 60 % of training images. With a different random seed, the same generator builds a fixed **field-simulated test set**, enabling an honest lab-vs-field comparison and an ablation against a baseline trained with the simulator switched off (all else identical).

### 5.3 Explainability – Grad-CAM
Gradients of the predicted-class score with respect to the last convolutional block's feature maps give a heat-map (Selvaraju et al., 2017). We also report the **focus score**: the share of heat-map mass lying on the segmented leaf. The app warns when the model attends mainly to the background.

### 5.4 Severity estimation (classical CV, no learning)
(1) *Leaf segmentation*: Lab colour distance from the border-estimated background + Otsu threshold for plain backgrounds; Excess-Green/HSV vegetation index + morphological closing for cluttered ones. (2) *Cast-shadow suppression*: blue/purple dark pixels removed and the leaf limited to the neighbourhood of green tissue. (3) *Lesion segmentation*: non-green pixels inside the leaf – yellow/brown, dark necrotic, pale chlorotic – excluding glare and shadow. (4) *Severity* = lesion area / leaf area × 100, mapped to bands (Minimal <2 %, Low <10 %, Moderate <25 %, High <50 %, Severe). (5) A *plausibility check* marks the estimate unreliable when the cut-out is implausible; the app then shows "n/a" rather than a wrong number.

### 5.5 "I am not sure" detector
A prediction is *confident* only if the maximum soft-max probability ≥ 0.55, the margin between the top two classes ≥ 0.15 and the embedding's Mahalanobis distance to the nearest class centre (Lee et al., 2018; shared Ledoit-Wolf covariance, penultimate-layer features) is below a threshold calibrated at the 97th percentile of lab+field validation images. Very distant embeddings with almost no vegetation are labelled *not a leaf*. Uncertain results trigger "retake the photo" instead of treatment advice.

### 5.6 Advice, weather risk, diary, offline model
A bilingual knowledge base gives per-disease description, organic and chemical options and prevention. A rule per disease (temperature window + humidity) gives a Low/Medium/High **weather spread risk**. An **urgency** level combines disease type, damage % and weather. The SQLite **plant diary** fits a line to severity over time and reports *spreading / stable / recovering*. The model is exported to ONNX for PyTorch-free offline inference.

## 6. Results

### 6.1 Accuracy – lab vs field (test set, 456 images)
| Model | Lab accuracy | Field-simulated accuracy | Lab macro-F1 | Field macro-F1 |
|---|---|---|---|---|
| Baseline (no simulator) | 97.1% | **45.8%** | 0.972 | 0.477 |
| **FasalRakshak (with simulator)** | 96.5% | **86.8%** | 0.965 | 0.867 |

The simulator costs about 0.7 percentage point on lab photos but adds **41 points** on field-style photos. (Figures: `outputs/lab_vs_field.png`, `confusion_matrix.png`, `training_curve.png`.)

### 6.2 Knowing when not to answer
| | Lab | Field-simulated |
|---|---|---|
| Accuracy over all images | 96.5% | 86.8% |
| Share of images answered "confident" | 93.9% | 77.6% |
| **Accuracy when "confident"** | **98.4%** | **93.8%** |
| Accuracy on the images flagged "uncertain" | 67.9% | 62.7% |

On 100 non-leaf photos (bare soil/grass/gravel frames and generic scenes), 95.0% are *not* accepted as a confident diagnosis (26.0% are explicitly labelled "not a leaf"). Detector AUROC (leaf vs non-leaf): soft-max confidence 0.93, Mahalanobis distance alone 0.79 – i.e. Mahalanobis alone was *weaker* here; the combined rule is what is used.

### 6.3 Severity (classical CV)
| | Lab photos | Field-simulated |
|---|---|---|
| Leaves where damage % is judged measurable | 95.4% | 84.0% |
| Median damage – healthy leaves | 0.4% | 1.8% |
| Median damage – diseased leaves | 7.7% | 9.4% |
| AUROC (diseased vs healthy, measurable only) | 0.86 | 0.73 |

Severity is a heuristic without ground-truth lesion masks, so we validate it only by its ability to separate healthy from diseased leaves; it is clearly weaker on cluttered backgrounds (`outputs/severity_box.png`).

### 6.4 Explainability
Mean share of Grad-CAM attention on the leaf: lab 67%, field-simulated 67% (`outputs/gallery.jpg` shows photo | Grad-CAM | severity overlay).

### 6.5 Deployment
ONNX FP32: 16.9 MB, 5.8 ms/image on a CPU, accuracy 96.5% (identical to PyTorch; max logit difference 6e-06). Naive post-training int8 quantisation was tried but reduced accuracy to ~17 %, so it was rejected.

## 7. Discussion
*Why the baseline collapses:* a network trained only on studio photos can use the plain background and lighting as shortcuts; moving the leaf into new surroundings breaks them. Training on composited backgrounds removes the shortcut. *Why the "confident" accuracy matters:* a farmer is better served by "retake the photo" than by a confident wrong spray recommendation – answering only when confident raises field accuracy from 86.8% to 93.8% at the price of 22.4% deferred cases.

## 8. Limitations (be upfront about these in the viva)
1. The field test set is **simulated** by the same generator family as the training augmentation; real farm photos will be harder. Testing on PlantDoc or own phone photos is the next step.
2. PlantVillage has multiple photos of the same leaf, so a random split leaks near-duplicates; lab accuracy is optimistic. Split by plant for a stricter test.
3. Small training subset (160 images/class) and short CPU training.
4. Severity is heuristic; shadows can inflate healthy tomato leaves and cluttered backgrounds can defeat segmentation.
5. Treatment advice is general; products and doses must be confirmed with a local agriculture officer / KVK and the label.

## 9. Conclusion and future work
FasalRakshak shows that a modest, reproducible pipeline can be made far more useful than a plain classifier by (1) training for field conditions, (2) explaining itself, (3) measuring severity, (4) admitting uncertainty and (5) speaking the farmer's language. Future work: real-field evaluation, a learned lesion-segmentation network, more Indian crops and languages, quantisation-aware training and a native Android app.

## 10. References
1. Hughes, D. P., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics* (PlantVillage). arXiv:1511.08060.
2. Howard, A. et al. (2019). *Searching for MobileNetV3*. ICCV.
3. Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual explanations from deep networks via gradient-based localization*. ICCV.
4. Lee, K., Lee, K., Lee, H., & Shin, J. (2018). *A simple unified framework for detecting out-of-distribution samples and adversarial attacks*. NeurIPS.
5. Singh, D. et al. (2020). *PlantDoc: A dataset for visual plant disease detection*. CoDS-COMAD.
6. Otsu, N. (1979). *A threshold selection method from gray-level histograms*. IEEE Trans. SMC.

## Appendix – likely viva questions
* **Why MobileNetV3?** Small (4.2 M parameters), fast on CPU/phones, strong ImageNet features for transfer learning.
* **Why does the baseline fail on field photos?** Shortcut learning on background/lighting; see Section 7.
* **How does Grad-CAM work?** Weight the last conv feature maps by the average gradient of the class score, sum, ReLU, upsample.
* **How is severity computed without deep learning?** Colour-space segmentation (Lab/HSV/Excess-Green), Otsu thresholding, morphology; Section 5.4.
* **What is Mahalanobis distance doing?** Measures how far an embedding is from the nearest class centre, scaled by the shared covariance; far = unfamiliar input.
* **What are the weaknesses?** Section 8 – especially that the field set is simulated.
