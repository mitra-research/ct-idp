# CT-IDP Technical Specification

## 1. Feature Extraction (`ct_idp.extraction`)
Given a RAS-canonicalized 3D CT NIfTI volume $I \in \mathbb{R}^{X \times Y \times Z}$ (Hounsfield Units) and multi-organ segmentation mask $M \in \mathbb{Z}_{\ge 0}^{X \times Y \times Z}$ with physical voxel spacing $(s_x, s_y, s_z)$ mm, CT-IDP computes deterministic physical-unit descriptors across 9 specialized extractors:
1. `OrganMorphologyExtractor`: Volume ($\text{cm}^3$), body-normalized ratios, bounding-box extents, max diameter, elongation, surface-to-volume proxy, HU percentiles ($p_5, p_{50}, p_{90}, p_{99}$), skewness, entropy, and multi-bin HU histograms across 117 structures.
2. `CardiothoracicExtractor`: Cardiothoracic ratio and chamber volumetry/attenuation.
3. `HepatobiliaryExtractor`: Liver-to-spleen HU differential, gallbladder morphology/stones, common bile duct (CBD) and intrahepatic duct calibers.
4. `VascularExtractor`: Thoracic/abdominal aortic maximum caliber, IVC dimensions, and lumen calcific/thrombotic heterogeneity.
5. `BowelExtractor`: Small bowel & colon calibers, wall thickness proxies, and dilation flags.
6. `FluidGasExtractor`: Peritoneal ascites, pleural effusion, and free-air/pneumothorax quantification.
7. `BoneExtractor`: Vertebral trabecular HU statistics and cortical/morphometric fracture indicators.
8. `KidneyExtractor`: Renal cortical/medullary attenuation and focal hypodense cyst characterization.
9. `AppendixExtractor`: Pericecal localization and periappendiceal fat-stranding statistics.

## 2. Sparse Interpretable Classification (`ct_idp.classification` & `ct_idp.hub`)
- **Stage 0 (Unsupervised Correlation Pruning):** Prunes collinear features with $|r| > 0.95$ on train+val.
- **Stage 1 (5-Fold Elastic-Net CV Selection):** Selects features retained in $\ge 3/5$ stratified folds (grid $C \in \{10^{-3}, 10^{-2}, 10^{-1}, 1.0\}$, $\ell_1\text{-ratio} \in \{0.1, 0.5, 0.9\}$, scored by validation AP).
- **Stage 2 (Final Fit & Standardized Inference):** Balanced SAGA logistic regression ($C=0.1, \ell_1\text{-ratio}=0.5$). Standardized z-scores use training-set $(\mu_j, \sigma_j)$ only; missing features impute to $z_j = 0$.
