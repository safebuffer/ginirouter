# GiniRoute

**Per-image choice between classifier guidance and classifier-free guidance for diffusion-based anomaly detection in medical images.**

Code and per-image results for the paper *Label-Free Per-Image Selection Between Classifier and Classifier-Free Guidance for Diffusion-Based Medical Anomaly Detection: Guidance Is Not a Hyperparameter* (S. Khadravi, A. Okatan, S. Sevgen, H. M. Hamed; under review at *Journal of Imaging*).

---

## The problem

Diffusion anomaly detectors reconstruct a healthy version of the input and flag the difference. The reconstruction can be steered with **classifier guidance (CG)** or **classifier-free guidance (CFG)**, and the choice is usually treated as a setting you fix once. It shouldn't be. With the same backbone, the same images and the same post-processing, the better paradigm changes with the dataset:

**Brain MRI (BraTS).** Both paradigms find the tumour; CG (`baseline`) is the stronger one on this dataset.

![BraTS sample](sample_output/brats/brats_main/comparison_007_BraTS20_Training_016_086.png)

**Spine MRI (SPIDER).** The CG map is noise. CFG (`cfg`) lights up the lesion.

![SPIDER sample](sample_output/spider/spider_main/comparison_009_124_12.png)

**Chest X-ray (CheXpert).** Same pattern: CG highlights the wrong region, CFG finds the lesion.

![CheXpert sample](sample_output/chexpert/chexpert_cfg/comparison_009_healthy_train_patient00792_study1_view1_frontal.png)

<sub>Columns: input, lesion mask, CG map, CG + calibration, CFG map, CFG + calibration. Held-out test slices.</sub>

## The method

GiniRoute runs both branches and keeps, for each image, the anomaly map whose mass is more concentrated, measured by the Gini coefficient over the image foreground. A real lesion gives a peaked map; a failed reconstruction spreads error everywhere. The rule needs no labels, no validation set and no tuning.

## Model weights

Checkpoints are not stored in git. To re-evaluate the reported runs, put each run's `diffusion/ckpt/` and `classifier/ckpt/` under `results/<run_name>/`, using the run names from `records/`.

## Acknowledgements

The diffusion code builds on [openai/guided-diffusion](https://github.com/openai/guided-diffusion) and on [Wolleb et al., *Diffusion Models for Medical Anomaly Detection*](https://github.com/JuliaWolleb/diffusion-anomaly) (MICCAI 2022). Both are MIT licensed, as is this repository (see `LICENSE`).
