# Endothelial restoration distinguishes regeneration from non-regenerative healing in a mouse corneal alkali burn model 

This repository contains code for the analysis of light sheet fluorescent microscopy images of mouse corneas after regenerative and non-regenerative alkali burn injury

## Abstract

A central goal of regenerative medicine is to shift the response to injury from non-regenerative toward regenerative program. Comparing the programs within the same organ following different injury severities is a promising strategy to find targets for this shift toward regeneration. Here we compared regenerative and non-regenerative corneal healing programs following alkali burn injury in mice. We acquired a ~100-terabyte light sheet fluorescent microscopy image dataset of corneas following application of 0.5M NaOH, which induced regenerative healing, or 1.5M NaOH, which induced non-regenerative healing. Nuclei channel images were automatically segmented into corneal compartments and subjected to three-dimensional morphometric analysis. Quantitative lineage tracing analyses of stromal and endothelial cells and nerve fibers were performed using Prrx1-CreERT2/R26R-Confetti and PTHrP-CreERT2/CAG-tdTomato mouse strains, respectively. Extensive full-thickness necrosis induced prominent inflammatory infiltration in both groups, although infiltration was generally greater during non-regenerative healing. During regeneration, normal epithelial and endothelial structure and barrier function were restored by day 3, whereas endothelial restoration was not observed during non-regenerative healing. Both stromal and endothelial cells underwent clonal expansion, with stromal clonal expansion being more pronounced during non-regenerative healing. Nerve fibers were progressively restored during regeneration, whereas non-regenerative healing was accompanied by aberrant hyperinnervation of the stroma and endothelial zone. Our findings identify timely endothelial restoration as the most consistent structural feature distinguishing regenerative from non-regenerative corneal healing and suggest that the balance between endothelial regeneration and fibrotic endothelial transformation may be a key early determinant of the healing outcome. 

## Description

Note, that the original images in the project were stored as /main_archive/sample_full/sample_full/sample_fused_tp_0_ch_1.tiff structure, and all scripts parse this structure to locate original images. To launch all scripts - update file pathways in the code.

### Dual-view image stitching (`Stitching` folder)



### Nuceli and corneal layer segmentation (`Segmentation` folder)

The code contain scripts to perform segmentation of the original nuclei image channel to signal (individual nuclei) and background, extract centroids from segmented images, and classify the centroids as epithelial, stromal, endothelial, or non-corneal nuclei.

To run the pipeline update original image locations in the main `pipeline_batch.py` file and run it. All folders from `Segmentation` should be downloaded for the pipeline execution.

### Three-Dimensional Image Morphometry (`Segmentation` folder)

The code contains scripts for epithelial and stromal thickness and density calculation (`thickness_density` subfolder) and inflammatory infiltrate volume calculation (`inflammation` subfolder).

#### Thickness and density calculation (`thickness_density` subfolder)

Scripts `visualize_epithelium_thickness.py` and `visualize_stroma_thickness.py` compute thickness data in epithelium and stroma in each latitude-azimuth bin and save CSV resulting tables and visualization images. Scripts `compute_mean_thickness_table.py` and `compute_density_table.py` parse the saved CSV to generate sample-level metrics. Script `visualize_lat_vs_distance_scatter.py` visualizes the distribution of cell nuceli by depth (distance from corneal anterior surface) and latitude.

#### Inflammatory infiltrate volume calculation (`inflammation` subfolder)

Script `apply_voronoi_class23_mask.py` filters downsampled original nuclei channel images to retain only voxels whose closest centroid is stromal or endothelial and saves the output image. Script `otsu_largest_cc_volumes.py` process the output images by Otsu thresolding and calculates the volume of the largest connected component.

### Prrx1-CreERT2/R26R-Confetti lineage tracing analysis (`Prrx1` folder)

The code contains scripts to process original Confetti channel images by background subtraction and fluorescent crosstalk correction and add Confetti colors to centroids CSV (`confetti_mask_colors.py`), to covert Confetti colors (4 columns) to a Confetti signature (1 column) (`collapse_color_columns.py`), to split stromal and endothelial centroids to separate tables (`split_stroma_endothelium.py`), to filter centroids by latitude < 30 degrees (`filter_latitude30.py`), and finally to calculate clonal expansion metrics from CSV tables (`clonal_expansion_cone.py`).

### PTHrP-CreERT2/CAG-tdTomato lineage tracing analysis (`Pthrp` folder)

Script `compute_pthrp_ch3_full_volumes.py` filters tdTomato channel images to retain only voxels in latitude < 30 degrees whose nearest centroids are epithelial, stromal or endothelial, convert images to binary masks, and calculates nerve fibers volume in separately for epithelium and stroma.

## Dependencies

The required packages are listed in `requirements.txt` files contained in each folder and could be easily installed via `pip install -r requirements.txt`.



