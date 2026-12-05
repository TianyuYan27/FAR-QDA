# FAR-QDA Simulation Code

This repository contains the MATLAB code for the simulation study in Table 1 of
*Quadratic Discriminant Analysis for Sparse Functional Data with
Classification-Guided Component Selection*.

The study covers three sparse observation designs, four data-generating models,
and two sparsity settings (`M = 5` and `M = 7`), with 100 repetitions per
setting. The number of basis functions in the data-generating model serves as
the upper bound for dimension selection. For fQDA, the candidate dimension is
also capped at `M`, following the discrete-observation formulation of
[Wang et al. (2024), Section 4.2](https://doi.org/10.5705/ss.202022.0057).
FAR-QDA jointly selects the number of retained components and $\rho$ by
stratified fivefold cross-validation. PACE-QDA applies full QDA to pooled PACE
scores.

## Getting Started

Use MATLAB R2023a with Statistics and Machine Learning Toolbox and Parallel
Computing Toolbox. The camera-ready Table 1 results are in
[`simulation_results.csv`](./simulation_results.csv).

From this directory, set the paths for the libraries you use. Point
`FLDA_PATH` at the directory containing `fldafit.m`.

```matlab
setenv('PACE_PATH', '/path/to/PACE_matlab-master');
setenv('FLDA_PATH', '/path/to/FLDA');
setenv('FDAM_PATH', '/path/to/fdaM');
```

Prepare the shared samples first, then run the methods you want to reproduce.

```matlab
setenv('NREP', '100');
setenv('SLURM_CPUS_PER_TASK', '4');

simulation_samples(100);
Simulation_FAR_QDA([], [], 100);
run('Simulation_PACE_QDA.m');
run('Simulation_fQDA_QD.m');
run('Simulation_FLDA.m');
```

For the default settings, every method reads the same cached training and
test samples. The call `simulation_samples(100)` creates any missing samples in
`flda_data/` using the original FAR-QDA seeds and observation designs.
Set `FLDA_DATA_DIR` to reuse a cache at a different path.

Each driver creates its own results directory beside the scripts.

## Third-Party Software

- **PACE 2.17 for MATLAB.** FAR-QDA and PACE-QDA use PACE to estimate functional principal component scores for sparsely and irregularly observed functional data. PACE is distributed under the BSD 3-Clause License. We acknowledge the original contributions of Yao, Müller, and Wang (2005) in developing the PACE methodology. For software and licensing details, see the [PACE project page](https://www.stat.ucdavis.edu/PACE/download.html) and the [original paper](https://doi.org/10.1198/016214504000001745).
- **FLDA for MATLAB.** The FLDA baseline uses Simon Dablemont’s MATLAB implementation of the method by James and Hastie (2001). Download the MATLAB version from Gareth M. James’s research page. [Author’s software page](https://www.garethmjames.com/research) · [FLDA paper](https://doi.org/10.1111/1467-9868.00297)
- **fdaM.** The FLDA implementation uses Jim Ramsay’s MATLAB functional data analysis toolbox to construct spline bases. [McGill MATLAB software archive](https://www.psych.mcgill.ca/misc/fda/downloads/FDAfuns/Matlab/)

## Authors

Tianyu Yan<sup>1</sup>, Wei Zhang<sup>1</sup>, Mingxue Quan<sup>2</sup>, Lijia Wang<sup>1,&#42;</sup>, Xinyue Li<sup>1,&#42;</sup>

\* Co-corresponding authors.
