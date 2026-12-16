"""
Merlin dataset: Disease -> scalar feature mapping.

This is the BASE config for Merlin. The pipeline will generate pruned versions:
- disease_config_corr_pruned.py (after correlation pruning)
- disease_config_cv_pruned.py (after CV feature selection)
- disease_config_final.py (final model features)

NOTE: This config uses the standardized naming conventions matching the Merlin parquet:
- _volume_cc instead of _vol_cc
- _bbox_x_mm, _bbox_y_mm, _bbox_z_mm instead of _bbox_lr_mm, _bbox_ap_mm, _bbox_is_mm
- vertebrae_ prefix for vertebral features (e.g., vertebrae_L1_mean_hu)
- lung_*_lobe_* naming (e.g., lung_lower_lobe_left_volume_cc)
- _max_diameter_mm instead of _max_diam_3d_mm
- urinary_bladder_ instead of bladder_
- total_body_volume_cc (no _x suffix)
- _atelectasis_frac instead of _atelectasis_ratio
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class DiseaseConfig:
    """Scalar feature names used for prediction."""

    scalar_features: List[str] = field(default_factory=list)
    derived_features: List[str] = field(default_factory=list)


DISEASE_CONFIGS: Dict[str, DiseaseConfig] = {
    # =========================================================================
    # ORGAN ENLARGEMENT
    # =========================================================================
    "hepatomegaly": DiseaseConfig(
        scalar_features=[
            # Basic volume & size
            "liver_volume_cc",
            "liver_to_body_ratio",
            "liver_max_diameter_mm",
            "liver_bbox_y_mm",
            "liver_bbox_z_mm",
            "liver_bbox_x_mm",
            # Derived morphology features (NEW)
            "liver_occupancy_extent",
            "liver_volumetric_ratio",
            "liver_z_height_index",
            "liver_elongation_ratio",
            "liver_surface_to_volume_proxy",
            "liver_touches_border",
            # HU statistics
            "liver_mean_hu",
            "liver_median_hu",
            "liver_p5_hu",
            "liver_p10_hu",
            "liver_p25_hu",
            "liver_p75_hu",
            "liver_p90_hu",
            "liver_p95_hu",
            "liver_p99_hu",
            "liver_max_hu",
            "liver_std_hu",
            "liver_hu_entropy",
            "liver_hu_range",
            "liver_hu_skewness",
            # HU histograms
            "liver_hu_hist_0",
            "liver_hu_hist_1",
            "liver_hu_hist_2",
            "liver_hu_hist_3",
            "liver_hu_hist_4",
            "liver_hu_hist_5",
            "liver_hu_hist_6",
            "liver_hu_hist_7",
            # Derived density features (NEW)
            "liver_density_cv",
            "liver_water_fraction",
            "liver_spleen_hu_diff",
            # Context
            "total_body_volume_cc",
            "lung_total_to_body_ratio",
            "lung_total_volume_cc",
            "pancreas_liver_vol_ratio",
            "spleen_volume_cc",
            "spleen_to_body_ratio",
        ],
    ),
    "splenomegaly": DiseaseConfig(
        scalar_features=[
            # Volume & size
            "spleen_volume_cc",
            "spleen_to_body_ratio",
            "spleen_max_diameter_mm",
            "spleen_bbox_y_mm",
            "spleen_bbox_z_mm",
            "spleen_bbox_x_mm",
            # HU statistics
            "spleen_mean_hu",
            "spleen_median_hu",
            "spleen_p5_hu",
            "spleen_p10_hu",
            "spleen_p25_hu",
            "spleen_p75_hu",
            "spleen_p90_hu",
            "spleen_p99_hu",
            "spleen_max_hu",
            "spleen_std_hu",
            "spleen_hu_entropy",
            # HU histograms
            "spleen_hu_hist_0",
            "spleen_hu_hist_1",
            "spleen_hu_hist_2",
            "spleen_hu_hist_3",
            "spleen_hu_hist_4",
            "spleen_hu_hist_5",
            "spleen_hu_hist_6",
            "spleen_hu_hist_7",
            # Comparisons
            "liver_spleen_hu_diff",
            "liver_volume_cc",
            # Context
            "total_body_volume_cc",
            "lung_total_to_body_ratio",
            "lung_total_volume_cc",
        ],
    ),
    "cardiomegaly": DiseaseConfig(
        scalar_features=[
            # Volume & size
            "heart_volume_cc",
            "heart_to_body_ratio",
            "heart_max_diameter_mm",
            "heart_bbox_y_mm",
            "heart_bbox_z_mm",
            "heart_bbox_x_mm",
            # HU statistics
            "heart_mean_hu",
            "heart_median_hu",
            "heart_p10_hu",
            "heart_p25_hu",
            "heart_p75_hu",
            "heart_p90_hu",
            "heart_p99_hu",
            "heart_max_hu",
            "heart_p5_hu",
            "heart_std_hu",
            # Lung volumes (cardiothoracic ratio context)
            "total_lung_volume_cc",
            "lung_lower_lobe_left_volume_cc",
            "lung_lower_lobe_right_volume_cc",
            "lung_upper_lobe_left_volume_cc",
            "lung_upper_lobe_right_volume_cc",
            "lung_middle_lobe_right_volume_cc",
            "lung_total_to_body_ratio",
            # Context
            "total_body_volume_cc",
        ],
    ),
    "prostatomegaly": DiseaseConfig(
        scalar_features=[
            "prostate_volume_cc",
            "prostate_to_body_ratio",
            "prostate_max_diameter_mm",
            "prostate_bbox_y_mm",
            "prostate_bbox_z_mm",
            "prostate_bbox_x_mm",
            "prostate_mean_hu",
            "prostate_p10_hu",
            "prostate_p25_hu",
            "prostate_p99_hu",
            "prostate_std_hu",
            "urinary_bladder_volume_cc",
            "urinary_bladder_max_diameter_mm",
        ],
    ),

    # =========================================================================
    # HU-BASED CONDITIONS
    # =========================================================================
    "hepatic_steatosis": DiseaseConfig(
        scalar_features=[
            # Liver HU statistics (fat lowers HU)
            "liver_mean_hu",
            "liver_median_hu",
            "liver_p5_hu",
            "liver_p10_hu",
            "liver_p25_hu",
            "liver_p75_hu",
            "liver_p90_hu",
            "liver_p99_hu",
            "liver_max_hu",
            "liver_std_hu",
            "liver_hu_entropy",
            "liver_hu_range",
            "liver_hu_skewness",
            # Liver HU histograms
            "liver_hu_hist_0",
            "liver_hu_hist_1",
            "liver_hu_hist_2",
            "liver_hu_hist_3",
            "liver_hu_hist_4",
            "liver_hu_hist_5",
            "liver_hu_hist_6",
            "liver_hu_hist_7",
            # Liver-spleen comparison (key for steatosis!)
            "liver_spleen_hu_diff",
            # Liver density features
            "liver_water_fraction",
            "liver_density_cv",
            # Spleen HU statistics (reference organ)
            "spleen_mean_hu",
            "spleen_median_hu",
            "spleen_p5_hu",
            "spleen_p10_hu",
            "spleen_p25_hu",
            "spleen_p75_hu",
            "spleen_p90_hu",
            "spleen_max_hu",
            # Spleen HU histograms
            "spleen_hu_hist_0",
            "spleen_hu_hist_1",
            "spleen_hu_hist_2",
            "spleen_hu_hist_3",
            "spleen_hu_hist_4",
            "spleen_hu_hist_5",
            "spleen_hu_hist_6",
            "spleen_hu_hist_7",
            # Volumes
            "liver_volume_cc",
            "liver_to_body_ratio",
            "spleen_volume_cc",
        ],
    ),
    "osteopenia": DiseaseConfig(
        scalar_features=[
            "lumbar_hu_mean",
            "lumbar_hu_p10",
            "lumbar_hu_p90",
            "lumbar_hu_std",
            "vertebrae_L1_mean_hu",
            "vertebrae_L1_std_hu",
            "vertebrae_L2_mean_hu",
            "vertebrae_L2_std_hu",
            "vertebrae_L3_mean_hu",
            "vertebrae_L3_std_hu",
            "vertebrae_L4_mean_hu",
            "vertebrae_L4_std_hu",
            "vertebrae_L5_mean_hu",
            "vertebrae_L5_std_hu",
            "vertebrae_T10_mean_hu",
            "vertebrae_T10_std_hu",
            "vertebrae_T11_mean_hu",
            "vertebrae_T11_std_hu",
            "vertebrae_T12_mean_hu",
            "vertebrae_T12_std_hu",
            "iliopsoas_left_mean_hu",
            "iliopsoas_right_mean_hu",
        ],
    ),
    "gallstones": DiseaseConfig(
        scalar_features=[
            # Calcification (key for stones!)
            "gallbladder_calcified_fraction",
            "gallbladder_calcified_volume_cc",
            # Volume & size
            "gallbladder_volume_cc",
            "gallbladder_to_body_ratio",
            "gallbladder_max_diameter_mm",
            # Shape
            "gallbladder_sphericity",
            # HU statistics (stones = high HU)
            "gallbladder_mean_hu",
            "gallbladder_median_hu",
            "gallbladder_p5_hu",
            "gallbladder_p10_hu",
            "gallbladder_p25_hu",
            "gallbladder_p75_hu",
            "gallbladder_p90_hu",
            "gallbladder_p99_hu",
            "gallbladder_max_hu",
            "gallbladder_std_hu",
            # HU histograms
            "gallbladder_hu_hist_0",
            "gallbladder_hu_hist_1",
            "gallbladder_hu_hist_2",
            "gallbladder_hu_hist_3",
            "gallbladder_hu_hist_4",
            "gallbladder_hu_hist_5",
            "gallbladder_hu_hist_6",
            "gallbladder_hu_hist_7",
            # Context
            "gallbladder_present",
            "liver_volume_cc",
        ],
    ),

    # =========================================================================
    # VASCULAR
    # =========================================================================
    "abdominal_aortic_aneurysm": DiseaseConfig(
        scalar_features=[
            "aorta_vessel_diam_max",
            "aorta_vessel_diam_p90",
            "aorta_vessel_diam_p75",
            "aorta_vessel_diam_p50",
            "aorta_vessel_diam_mean",
            "aorta_vessel_diam_std",
            "aorta_max_diam_location_z_mm",
            "aorta_bbox_z_mm",
            "aorta_bbox_y_mm",
            "aorta_bbox_x_mm",
            "aorta_volume_ml",
            "aorta_vessel_length_mm",
            "aorta_calc_fraction",
            "aorta_calc_volume_ml",
            "aorta_hu_min",
            "aorta_hu_p10",
            "aorta_hu_p25",
            "aorta_hu_mean",
            "aorta_hu_median",
            "aorta_hu_std",
        ],
    ),
    "aortic_valve_calcification": DiseaseConfig(
        scalar_features=[
            "aorta_calc_fraction",
            "aorta_calc_volume_ml",
            "aorta_hu_max",
            "aorta_hu_p90",
            "aorta_hu_p75",
            "aorta_hu_mean",
            "heart_mean_hu",
            "heart_p99_hu",
            "heart_max_hu",
            "heart_volume_cc",
            "aorta_bbox_z_mm",
            "heart_bbox_z_mm",
        ],
    ),
    "coronary_calcification": DiseaseConfig(
        scalar_features=[
            "heart_max_hu",
            "heart_p99_hu",
            "heart_p25_hu",
            "heart_mean_hu",
            "heart_std_hu",
            "heart_p10_hu",
            "heart_volume_cc",
            "heart_max_diameter_mm",
            "aorta_calc_fraction",
            "aorta_calc_volume_ml",
        ],
    ),
    "atherosclerosis": DiseaseConfig(
        scalar_features=[
            "aorta_calc_fraction",
            "aorta_calc_volume_ml",
            "aorta_hu_min",
            "aorta_hu_p10",
            "aorta_hu_p25",
            "aorta_hu_mean",
            "aorta_hu_median",
            "aorta_hu_std",
            "aorta_hu_p90",
            "aorta_hu_p75",
            "aorta_vessel_diam_mean",
            "aorta_vessel_diam_max",
            "aorta_vessel_diam_p50",
            "aorta_volume_ml",
            "aorta_hu_hist_0",
            "aorta_hu_hist_1",
            "aorta_hu_hist_2",
            "aorta_hu_hist_3",
            "aorta_hu_hist_4",
            "aorta_hu_hist_5",
            "aorta_hu_hist_6",
            "aorta_hu_hist_7",
        ],
    ),
    # Thrombosis detection using available vascular features
    # Note: Uses raw vascular features instead of derived thrombosis metrics
    # Key indicators: HU heterogeneity (filling defects), HU ratios, diameter changes
    "thrombosis": DiseaseConfig(
        scalar_features=[
            # Portal vein thrombosis indicators
            "portal_vein_and_splenic_vein_hu_mean",
            "portal_vein_and_splenic_vein_hu_std",
            "portal_vein_and_splenic_vein_hu_cv",
            "portal_vein_and_splenic_vein_hu_heterogeneity_std",
            "portal_vein_and_splenic_vein_hu_heterogeneity_cv",
            "portal_vein_and_splenic_vein_hu_heterogeneity_range",
            "portal_vein_and_splenic_vein_hu_heterogeneity_entropy",
            "portal_vein_and_splenic_vein_vessel_diam_mean",
            "portal_vein_and_splenic_vein_vessel_diam_max",
            "portal_vein_and_splenic_vein_vessel_diam_cv",
            "portal_vein_and_splenic_vein_vessel_length_mm",
            "portal_vein_and_splenic_vein_volume_ml",
            # IVC thrombosis indicators
            "inferior_vena_cava_hu_mean",
            "inferior_vena_cava_hu_std",
            "inferior_vena_cava_hu_cv",
            "inferior_vena_cava_hu_heterogeneity_std",
            "inferior_vena_cava_hu_heterogeneity_cv",
            "inferior_vena_cava_hu_heterogeneity_range",
            "inferior_vena_cava_hu_heterogeneity_entropy",
            "inferior_vena_cava_vessel_diam_mean",
            "inferior_vena_cava_vessel_diam_max",
            "inferior_vena_cava_vessel_diam_cv",
            "inferior_vena_cava_vessel_length_mm",
            "inferior_vena_cava_volume_ml",
            # Cross-vessel ratios (low ratio suggests poor opacification/thrombus)
            "pv_aorta_hu_ratio",
            "ivc_aorta_hu_ratio",
            # Aorta reference (for contrast phase assessment)
            "aorta_hu_mean",
            "aorta_hu_std",
        ],
    ),

    # =========================================================================
    # GI TRACT
    # =========================================================================
    "bowel_obstruction": DiseaseConfig(
        scalar_features=[
            # Small bowel
            "small_bowel_max_diameter_mm",
            "sb_max_diam_mm",
            "small_bowel_volume_cc",
            "small_bowel_to_body_ratio",
            # Small bowel HU
            "small_bowel_mean_hu",
            "small_bowel_median_hu",
            "small_bowel_p10_hu",
            "small_bowel_p25_hu",
            "small_bowel_p75_hu",
            "small_bowel_p90_hu",
            "small_bowel_p99_hu",
            "small_bowel_max_hu",
            "small_bowel_p5_hu",
            # Small bowel wall
            "small_bowel_wall_mean_hu",
            "small_bowel_wall_std_hu",
            "small_bowel_wall_p10_hu",
            "small_bowel_wall_p90_hu",
            # Colon
            "colon_max_diameter_mm",
            "colon_max_diam_mm",
            "colon_volume_cc",
            "colon_to_body_ratio",
            # Colon HU
            "colon_mean_hu",
            "colon_median_hu",
            "colon_p10_hu",
            "colon_p25_hu",
            "colon_p75_hu",
            "colon_p90_hu",
            "colon_p99_hu",
            "colon_max_hu",
            "colon_p5_hu",
            # Colon wall
            "colon_wall_mean_hu",
            "colon_wall_std_hu",
            "colon_wall_p10_hu",
            "colon_wall_p90_hu",
            # Duodenum
            "duodenum_max_diameter_mm",
            "duodenum_volume_cc",
            "duodenum_mean_hu",
            "duodenum_median_hu",
            "duodenum_p10_hu",
            "duodenum_p90_hu",
            # Ratios
            "sb_to_colon_diam_ratio",
        ],
    ),
    "appendicitis": DiseaseConfig(
        scalar_features=[
            "rlq_stranding_volume_cc",
            "rlq_stranding_fraction",
            "rlq_fluid_volume_cc",
            "rlq_fat_mean_hu",
            "rlq_fat_std_hu",
            "rlq_fat_p10_hu",
            "rlq_fat_p90_hu",
            "rlq_to_subcut_fat_ratio",
            "rlq_bowel_wall_mean_hu",
            "rlq_bowel_wall_std_hu",
            "rlq_calcification_volume_cc",
            "rlq_calcification_max_hu",
            "appendix_loc_confidence",
            "subcutaneous_fat_mean_hu",
            "colon_mean_hu",
            "colon_surr_fat_mean_hu",
            "colon_surr_fat_p90_hu",
        ],
    ),
    "hiatal_hernia": DiseaseConfig(
        scalar_features=[
            "hiatal_hernia_volume_cc",
            "hiatal_hernia_percent",
            "stomach_volume_cc",
            "stomach_total_volume_cc",
            "stomach_bbox_z_mm",
            "stomach_max_diameter_mm",
            "esophagus_volume_cc",
            "esophagus_bbox_z_mm",
            "esophagus_max_diameter_mm",
            "lung_lower_lobe_left_volume_cc",
            "lung_lower_lobe_right_volume_cc",
        ],
    ),
    "submucosal_edema": DiseaseConfig(
        scalar_features=[
            # Small bowel wall (edema = increased HU)
            "small_bowel_wall_mean_hu",
            "small_bowel_wall_std_hu",
            "small_bowel_wall_p10_hu",
            "small_bowel_wall_p90_hu",
            # Small bowel lumen
            "small_bowel_mean_hu",
            "small_bowel_median_hu",
            "small_bowel_std_hu",
            "small_bowel_p10_hu",
            "small_bowel_p25_hu",
            "small_bowel_p75_hu",
            "small_bowel_p90_hu",
            "small_bowel_p99_hu",
            # Colon wall
            "colon_wall_mean_hu",
            "colon_wall_std_hu",
            "colon_wall_p10_hu",
            "colon_wall_p90_hu",
            # Colon lumen
            "colon_mean_hu",
            "colon_median_hu",
            "colon_std_hu",
            "colon_p10_hu",
            "colon_p25_hu",
            "colon_p75_hu",
            "colon_p90_hu",
            "colon_p99_hu",
            # Diameters
            "small_bowel_max_diameter_mm",
            "colon_max_diameter_mm",
            # Fluid context
            "global_fluid_ratio",
            "ascites_volume_cc",
        ],
    ),
    "free_air": DiseaseConfig(
        scalar_features=[
            "free_air_volume_cc",
            "small_bowel_volume_cc",
            "colon_volume_cc",
            "small_bowel_max_diameter_mm",
            "colon_max_diameter_mm",
            "liver_volume_cc",
            "liver_bbox_z_mm",
            "ascites_volume_cc",
        ],
    ),

    # =========================================================================
    # HEPATOBILIARY
    # =========================================================================
    "biliary_ductal_dilation": DiseaseConfig(
        scalar_features=[
            # CBD measurements
            "cbd_diam_max_mm",
            "cbd_diam_mean_mm",
            "cbd_diam_p90_mm",
            "cbd_max_csa_mm2",
            "cbd_trace_confidence",
            "cbd_hu_contrast_to_liver",
            # Intrahepatic ducts
            "ihd_max_diam_mm",
            # Morphometric ratios (normalized measurements)
            "cbd_to_liver_volume_ratio",
            "cbd_to_porta_ratio",
            "cbd_to_pv_ratio",  # Biological ruler - radiologist favorite!
            "porta_hepatis_width_mm",
            # Contextual topology
            "pancreas_head_to_porta_distance_mm",
            # Gallbladder
            "gallbladder_volume_cc",
            "gallbladder_max_diameter_mm",
            "gallbladder_sphericity",  # Pear vs spherical (obstruction)
            "perigallbladder_fat_stranding",
            "gallbladder_mean_hu",
            "gallbladder_median_hu",
            "gallbladder_p10_hu",
            "gallbladder_p90_hu",
            # Liver
            "liver_volume_cc",
            "liver_mean_hu",
            "liver_median_hu",
            "liver_p10_hu",
            "liver_water_fraction",  # IHD dilation proxy
            "liver_hu_skewness",
            # Pancreas
            "pancreas_volume_cc",
            "pancreas_mean_hu",
            "pancreas_median_hu",
            "pancreas_p10_hu",
            "pancreas_p90_hu",
            "peripancreatic_fat_stranding",
            # Portal vein (NEW - for CBD/PV ratio)
            "portal_vein_and_splenic_vein_volume_ml",
            "portal_vein_diam_mean_mm",
            "portal_vein_diam_max_mm",
            "portal_vein_and_splenic_vein_vessel_diam_mean",
            "portal_vein_and_splenic_vein_hu_mean",
            "portal_vein_and_splenic_vein_hu_median",
            "portal_vein_and_splenic_vein_hu_std",
        ],
    ),
    "surgically_absent_gallbladder": DiseaseConfig(
        scalar_features=[
            "gallbladder_present",
            "gallbladder_volume_cc",
            "gallbladder_sphericity",  # Will be 0.0 for absent GB
            "perigallbladder_fat_stranding",  # Will be 0.0 for absent GB
            "liver_volume_cc",
            "liver_bbox_x_mm",
            "liver_bbox_y_mm",
            "cbd_diam_mean_mm",
            "cbd_diam_max_mm",
            "cbd_to_liver_volume_ratio",  # Post-chole patients may have dilated CBD
        ],
    ),

    # =========================================================================
    # PANCREAS
    # =========================================================================
    "pancreatic_atrophy": DiseaseConfig(
        scalar_features=[
            # Volume & size (key for atrophy!)
            "pancreas_volume_cc",
            "pancreas_to_body_ratio",
            "pancreas_liver_vol_ratio",
            "pancreas_max_diameter_mm",
            "pancreas_bbox_y_mm",
            "pancreas_bbox_z_mm",
            "pancreas_bbox_x_mm",
            # HU statistics
            "pancreas_mean_hu",
            "pancreas_median_hu",
            "pancreas_p10_hu",
            "pancreas_p25_hu",
            "pancreas_p75_hu",
            "pancreas_p90_hu",
            "pancreas_p99_hu",
            "pancreas_max_hu",
            "pancreas_p5_hu",
            "pancreas_std_hu",
            "pancreas_hu_entropy",
            # Context
            "liver_volume_cc",
            "total_body_volume_cc",
        ],
    ),

    # =========================================================================
    # KIDNEYS
    # =========================================================================
    "hydronephrosis": DiseaseConfig(
        scalar_features=[
            # Volume & size
            "kidney_left_volume_cc",
            "kidney_right_volume_cc",
            "kidney_left_to_body_ratio",
            "kidney_right_to_body_ratio",
            "kidney_left_max_diameter_mm",
            "kidney_right_max_diameter_mm",
            "kidney_left_bbox_z_mm",
            "kidney_right_bbox_z_mm",
            # Shape features (NEW - key for hydronephrosis!)
            "kidney_left_sphericity",
            "kidney_right_sphericity",
            # Fluid features
            "kidney_left_fluid_fraction",
            "kidney_right_fluid_fraction",
            "kidney_left_low_hu_density",
            "kidney_right_low_hu_density",
            "kidney_left_low_hu_fraction",
            "kidney_right_low_hu_fraction",
            "kidney_left_high_hu_fraction",
            "kidney_right_high_hu_fraction",
            # Asymmetry features (NEW - critical for unilateral hydro!)
            "kidney_volume_asymmetry",
            "kidney_fluid_fraction_asymmetry",
            "kidney_low_hu_density_asymmetry",
            "kidney_sphericity_asymmetry",
            # HU statistics - left
            "kidney_left_mean_hu",
            "kidney_left_median_hu",
            "kidney_left_p5_hu",
            "kidney_left_p10_hu",
            "kidney_left_p25_hu",
            "kidney_left_p75_hu",
            "kidney_left_p90_hu",
            "kidney_left_p99_hu",
            "kidney_left_std_hu",
            "kidney_left_hu_entropy",
            # HU statistics - right
            "kidney_right_mean_hu",
            "kidney_right_median_hu",
            "kidney_right_p5_hu",
            "kidney_right_p10_hu",
            "kidney_right_p25_hu",
            "kidney_right_p75_hu",
            "kidney_right_p90_hu",
            "kidney_right_p99_hu",
            "kidney_right_std_hu",
            "kidney_right_hu_entropy",
            # Cyst burden
            "cyst_left_volume_cc",
            "cyst_right_volume_cc",
            "kidney_left_cyst_burden",
            "kidney_right_cyst_burden",
        ],
    ),
    "renal_cyst": DiseaseConfig(
        scalar_features=[
            # Cyst volumes
            "cyst_left_volume_cc",
            "cyst_right_volume_cc",
            "kidney_left_cyst_burden",
            "kidney_right_cyst_burden",
            # Kidney volumes
            "kidney_left_volume_cc",
            "kidney_right_volume_cc",
            "kidney_left_max_diameter_mm",
            "kidney_right_max_diameter_mm",
            # Shape (NEW - cysts change kidney shape)
            "kidney_left_sphericity",
            "kidney_right_sphericity",
            # Fluid features
            "kidney_left_fluid_fraction",
            "kidney_right_fluid_fraction",
            "kidney_left_low_hu_fraction",
            "kidney_right_low_hu_fraction",
            "kidney_left_low_hu_density",
            "kidney_right_low_hu_density",
            # HU statistics - left
            "kidney_left_mean_hu",
            "kidney_left_median_hu",
            "kidney_left_p5_hu",
            "kidney_left_p10_hu",
            "kidney_left_hu_entropy",
            # HU statistics - right
            "kidney_right_mean_hu",
            "kidney_right_median_hu",
            "kidney_right_p5_hu",
            "kidney_right_p10_hu",
            "kidney_right_hu_entropy",
        ],
    ),
    "renal_hypodensities": DiseaseConfig(
        scalar_features=[
            # Low HU features (NEW - direct hypodensity measure)
            "kidney_left_low_hu_fraction",
            "kidney_right_low_hu_fraction",
            "kidney_left_low_hu_density",
            "kidney_right_low_hu_density",
            # Fluid features
            "kidney_left_fluid_fraction",
            "kidney_right_fluid_fraction",
            # High HU features (NEW - contrast to hypodensities)
            "kidney_left_high_hu_fraction",
            "kidney_right_high_hu_fraction",
            # HU statistics - left
            "kidney_left_mean_hu",
            "kidney_left_median_hu",
            "kidney_left_p5_hu",
            "kidney_left_p10_hu",
            "kidney_left_p25_hu",
            "kidney_left_std_hu",
            "kidney_left_hu_entropy",
            # HU statistics - right
            "kidney_right_mean_hu",
            "kidney_right_median_hu",
            "kidney_right_p5_hu",
            "kidney_right_p10_hu",
            "kidney_right_p25_hu",
            "kidney_right_std_hu",
            "kidney_right_hu_entropy",
            # Volumes
            "kidney_left_volume_cc",
            "kidney_right_volume_cc",
        ],
    ),

    # =========================================================================
    # THORAX
    # =========================================================================
    "pleural_effusion": DiseaseConfig(
        scalar_features=[
            "pleural_effusion_volume_cc",
            "total_lung_volume_cc",
            "lung_lower_lobe_left_volume_cc",
            "lung_lower_lobe_right_volume_cc",
            "lung_lower_lobe_left_mean_hu",
            "lung_lower_lobe_right_mean_hu",
            "lung_lower_lobe_left_atelectasis_volume_cc",
            "lung_lower_lobe_right_atelectasis_volume_cc",
            "lung_lower_lobe_left_p10_hu",
            "lung_lower_lobe_right_p10_hu",
            "global_fluid_ratio",
            "ascites_volume_cc",
        ],
    ),
    "atelectasis": DiseaseConfig(
        scalar_features=[
            "total_atelectasis_volume_cc",
            "total_atelectasis_frac",
            "lower_lobe_atelectasis_burden",
            "lung_lower_lobe_left_atelectasis_volume_cc",
            "lung_lower_lobe_right_atelectasis_volume_cc",
            "lung_upper_lobe_left_atelectasis_volume_cc",
            "lung_upper_lobe_right_atelectasis_volume_cc",
            "lung_middle_lobe_right_atelectasis_volume_cc",
            "lung_lower_lobe_left_atelectasis_frac",
            "lung_lower_lobe_right_atelectasis_frac",
            "lung_upper_lobe_left_atelectasis_frac",
            "lung_upper_lobe_right_atelectasis_frac",
            "lung_middle_lobe_right_atelectasis_frac",
            "lung_lower_lobe_left_mean_hu",
            "lung_lower_lobe_right_mean_hu",
            "lung_upper_lobe_left_mean_hu",
            "lung_upper_lobe_right_mean_hu",
            "total_lung_volume_cc",
            "lung_lower_lobe_left_volume_cc",
            "lung_lower_lobe_right_volume_cc",
        ],
    ),

    # =========================================================================
    # FLUID COLLECTIONS
    # =========================================================================
    "ascites": DiseaseConfig(
        scalar_features=[
            "ascites_volume_cc",
            "ascites_largest_component_cc",
            "liver_volume_cc",
            "liver_mean_hu",
            "global_fluid_ratio",
            "pleural_effusion_volume_cc",
            "small_bowel_volume_cc",
            "colon_volume_cc",
            "subcutaneous_fat_mean_hu",
        ],
    ),
    "anasarca": DiseaseConfig(
        scalar_features=[
            "ascites_volume_cc",
            "pleural_effusion_volume_cc",
            "global_fluid_ratio",
            "subcutaneous_fat_mean_hu",
            "liver_volume_cc",
            "liver_mean_hu",
            "kidney_left_volume_cc",
            "kidney_right_volume_cc",
            "heart_volume_cc",
        ],
    ),

    # =========================================================================
    # ONCOLOGY
    # =========================================================================
    "metastatic_disease": DiseaseConfig(
        scalar_features=[
            "liver_volume_cc",
            "liver_hu_entropy",
            "liver_hu_range",
            "liver_mean_hu",
            "liver_std_hu",
            "liver_p10_hu",
            "lung_total_soft_tissue_volume_cc",
            "lung_total_soft_tissue_fraction",
            "lung_total_hu_entropy",
            "lumbar_hu_mean",
            "lumbar_hu_std",
            "vertebrae_L1_mean_hu",
            "vertebrae_L2_mean_hu",
            "vertebrae_L3_mean_hu",
            "ascites_volume_cc",
            "pleural_effusion_volume_cc",
        ],
    ),
    "lymphadenopathy": DiseaseConfig(
        scalar_features=[
            "aorta_volume_ml",
            "aorta_vessel_diam_mean",
            "portal_vein_and_splenic_vein_volume_ml",
            "portal_vein_and_splenic_vein_vessel_diam_mean",
            "inferior_vena_cava_volume_ml",
            "inferior_vena_cava_vessel_diam_mean",
            "mediastinum_soft_tissue_volume_cc",
            "mediastinum_soft_tissue_fraction",
            "mediastinum_mean_hu",
            "aorta_hu_mean",
            "portal_vein_and_splenic_vein_hu_mean",
            "inferior_vena_cava_hu_mean",
        ],
    ),

    # =========================================================================
    # TRAUMA
    # =========================================================================
    "fracture": DiseaseConfig(
        scalar_features=[
            "vertebrae_L1_compression_ratio",
            "vertebrae_L2_compression_ratio",
            "vertebrae_L3_compression_ratio",
            "vertebrae_L4_compression_ratio",
            "vertebrae_T2_compression_ratio",
            "vertebrae_T3_compression_ratio",
            "vertebrae_T4_compression_ratio",
            "vertebrae_T5_compression_ratio",
            "vertebrae_T6_compression_ratio",
            "vertebrae_T7_compression_ratio",
            "vertebrae_T8_compression_ratio",
            "vertebrae_T9_compression_ratio",
            "vertebrae_T10_compression_ratio",
            "vertebrae_T11_compression_ratio",
            "vertebrae_T12_compression_ratio",
            "lumbar_hu_mean",
            "lumbar_hu_std",
            "vertebrae_L1_mean_hu",
            "vertebrae_L1_std_hu",
            "vertebrae_L2_mean_hu",
            "vertebrae_L2_std_hu",
            "vertebrae_L3_mean_hu",
            "vertebrae_L3_std_hu",
            "vertebrae_L4_mean_hu",
            "vertebrae_L4_std_hu",
            "vertebrae_L5_mean_hu",
            "vertebrae_L5_std_hu",
            # Note: max_fracture_probability not available in parquet
        ],
    ),
}

ALL_DISEASES = list(DISEASE_CONFIGS.keys())
