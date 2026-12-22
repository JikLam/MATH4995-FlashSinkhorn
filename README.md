# Warm Starts for FlashSinkhorn on Clustered Data

MATH4995 · Lam Chak Ki Jackie

This project compares zero initialisation with two ways to transfer dual potentials from a smaller weighted optimal transport problem. The main experiments use pickup and drop-off coordinates from Porto. Each section directory corresponds to the written report.

## Find the code

| Section | Code and saved results |
|---|---|
| 1.7 | [Forward benchmark reproduction](1.7_Forward_benchmark) — fixed-iteration comparison |
| 2.1 | [Clustering, centroids and weights](2.1_Weighted_coarse_problem) |
| 2.2 | [Direct cluster assignment](2.2_Direct_cluster_assignment/direct_lift.py) |
| 2.3 | [Soft weighted c-transform](2.3_Soft_weighted_c_transform/lift.py) |
| 2.4 | [Continuous solver changes](2.4_Full_solver/solver.diff) and [solver source](2.4_Full_solver/source/torch-ext/flash_sinkhorn/sinkhorn_solvers.py) |
| 3.1 | [Porto sampling, coordinate conversion and density plot](3.1_Porto_sampling) |
| 3.2 | [Shared implementation](3.2_Implementation/method.py) |
| 3.3 | [Marginal checks](3.3_Convergence_and_timing) and [example timing loop](4.4_Validation_and_accuracy/measure.py) |
| 4.1 | [Regularisation parameter](4.1_Regularisation_parameter) |
| 4.2 | [Cluster count and coarse tolerance](4.2_Cluster_count_and_tolerance) |
| 4.3 | [Clustering comparison](4.3_Clustering_algorithms) and [grid selection](4.3_Grid_selection) |
| 4.4 | [Five validation samples](4.4_Validation_and_accuracy) |
| 4.5 | [Dataset size](4.5_Scalability) |
| Appendix B | [Synthetic generator](Appendix_B_Synthetic_generator), [checking intervals](Appendix_B_Convergence_interval), [synthetic validation](Appendix_B_Synthetic_validation) |

The short section files in 2.1–2.3 are extracts from the shared implementation for reading. The experiment drivers use the full module. Each Section 4 directory contains the measured trials, summary CSV, settings, GPU driver and analysis script. Paths and archive handling were adapted for local execution. Cloud provisioning and credentials are excluded.

## Review the findings without a GPU

[Figures](figures) are included. Use Python 3.12 with reportlab and pypdfium2 to regenerate Figures 2–6 from the saved CSVs, from the repository root.

```sh
python 4.1_Regularisation_parameter/report_epsilon.py
python 4.2_Cluster_count_and_tolerance/report_refine.py
python 4.3_Clustering_algorithms/report_methods.py
python report_validation_scale.py
```

Times in the CSVs are in milliseconds. Overall runtime includes initialisation, full updates, checks and overhead. The baseline is measured separately in each study. Section 4.4 takes the median of five within-sample speedups. Its grid labels are occupied-cell counts on the selection sample. Widths stay fixed on fresh samples. Section 4.5 uses one nested sample per size. For Section 4.1, the 0.01 setting hit the time limit and has no converged runtime.

## Prepare the Porto inputs

Use NumPy 2.3.5 for sampling. Figure 1 uses Pillow and Times New Roman or DejaVu Serif. Download the UCI archive once, then generate the samples in order. The validation and scalability samplers exclude earlier trips. Run from a fresh clone. Compare regenerated frozen.json files with the committed hashes before measuring.

```sh
(cd 3.1_Porto_sampling && sh download.sh && shasum -a 256 -c archive.sha256 && python sample.py && python report_map.py)
(cd 4.4_Validation_and_accuracy && mkdir -p inputs samples && python sample.py)
(cd 4.5_Scalability && mkdir -p inputs samples && python sample.py)
git diff --exit-code -- '*/frozen.json'
```

## Run a measurement

The recorded Porto environment used NVIDIA A100 80 GB, PyTorch 2.8.0+cu128, Triton 3.4.0 and NumPy 2.1.2. Use a compatible Linux CUDA environment. Grid widths are supplied in grid.json. The offline grid search is in grid.py. To list choices run python run_study.py --help. Example for Section 4.2:

```sh
python run_study.py 4.2_Cluster_count_and_tolerance --gpu
```

Omit --gpu for input checks only. Each command creates a new runs/<study> directory and refuses to overwrite it. Move that directory before repeating. Measurements can take substantial time and disk space. The script does not rent or shut down GPUs. Original time caps and validation checks are retained. Timing and assignments can vary by hardware and floating-point reductions. The synthetic studies use the archived simulated arrays and the same runner. The earlier forward benchmark is separate and requires the original upstream package, GeomLoss, PyKeOps, JAX and OTT-JAX.

## Credits

- [FlashSinkhorn upstream](https://github.com/ot-triton-lab/flash-sinkhorn/tree/82a6d32f43f136c5db195b27be474c477a28f37f) by OT Triton Contributors. The bundled solver retains the [MIT licence](2.4_Full_solver/source/LICENSE). The diff records the project changes for continuous convergence checks.
- [Porto Taxi trajectory data](https://doi.org/10.24432/C55W25), Moreira-Matias et al., UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Endpoints were filtered, projected, sampled and aggregated. Raw trips are excluded.
