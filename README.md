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

Download and extract [`simulation.zip`](./simulation.zip). Use MATLAB R2023a
with Statistics and Machine Learning Toolbox and Parallel Computing Toolbox.
Run the following commands from the extracted `simulation/` directory.

```matlab
addpath(fullfile(pwd, 'Results_Conference_Paper'));
setenv('NREP', '100');
setenv('SLURM_CPUS_PER_TASK', '4');

Simulation_FAR_QDA([], [], 100);
run(fullfile(pwd, 'Results_Conference_Paper', ...
    'code_terminal_directPACEQDA_M57.m'));
run(fullfile(pwd, 'Results_Conference_Paper', ...
    'code_terminal_fqda_qd_trueJmax_M57.m'));
```

The last script runs both fQDA and QD. To run FLDA, first make sure the two
FLDA dependencies below are in place. Then run `prepare_table1_shared_data(100)`
followed by `code_terminal_flda_likelihood_trueJmax_M57.m` from
`Results_Conference_Paper/`.

The mean misclassification rates and standard deviations for Table 1 are in
`simulation/verification/Table1_paper_reference.csv`.

## Third-Party Software

- **PACE 2.17 for MATLAB.** FAR-QDA and PACE-QDA use PACE to estimate functional principal component scores. The archive includes PACE under the BSD 3-Clause license, with its original notice in `PACE_matlab-master/release2.17/LICENSE.txt`. Please cite Yao, Müller, and Wang (2005). [PACE project and license](https://www.stat.ucdavis.edu/PACE/download.html) · [PACE paper](https://doi.org/10.1198/016214504000001745)
- **FLDA for MATLAB.** The FLDA baseline uses Simon Dablemont’s MATLAB implementation of the method by James and Hastie (2001). Download the MATLAB version from Gareth M. James’s research page and place the extracted `FLDA/` directory inside `simulation/`. [Author’s software page](https://www.garethmjames.com/research) · [FLDA paper](https://doi.org/10.1111/1467-9868.00297)
- **fdaM.** The FLDA implementation uses Jim Ramsay’s MATLAB functional data analysis toolbox to construct spline bases. Download `fdaM.zip` and place the extracted `fdaM/` directory alongside `FLDA/` inside `simulation/`. [McGill MATLAB software archive](https://www.psych.mcgill.ca/misc/fda/downloads/FDAfuns/Matlab/)

## Authors

- Tianyu Yan
- Wei Zhang
- Mingxue Quan
- Lijia Wang (**Co-corresponding author**)
- Xinyue Li (**Co-corresponding author**)
