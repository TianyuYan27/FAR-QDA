# Simulation

The MATLAB scripts run the five methods in the settings of Table 1. The default run
covers three sparse designs, four models and two values of `M`, with 100
repetitions per setting.

The original Table 1 means and standard deviations are in
[`simulation_results.csv`](./simulation_results.csv).

## Requirements

Use MATLAB R2023a with Statistics and Machine Learning Toolbox and Parallel
Computing Toolbox. Download the following external libraries as needed.

- **FAR-QDA and PACE-QDA** use [PACE 2.17 for MATLAB](https://www.stat.ucdavis.edu/PACE/download.html).
- **FLDA** uses [Simon Dablemont's MATLAB implementation](https://www.garethmjames.com/research)
  and [Jim Ramsay's fdaM toolbox](https://www.psych.mcgill.ca/misc/fda/downloads/FDAfuns/Matlab/).
- **fQDA and QD** use the MATLAB toolboxes listed above. The fQDA baseline
  follows the discrete-observation formulation of
  [Wang et al. (2024), Section 4.2](https://doi.org/10.5705/ss.202022.0057).

## Run the simulations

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
