%% ========================================================================
%  Terminal simulation: fQDA and QD methods only
%% ========================================================================

clear; clc; close all;
setenv('LANG', 'en_US.UTF-8');

SCRIPT_DIR = fileparts(mfilename('fullpath'));
if isempty(SCRIPT_DIR), SCRIPT_DIR = pwd; end
addpath(SCRIPT_DIR, '-begin');

RUN_LABEL = getenv('RUN_LABEL');
if isempty(RUN_LABEL), RUN_LABEL = 'fQDA_QD_shared_samples'; end
OUTPUT_DIR_NAME = getenv('OUTPUT_DIR_NAME');
if isempty(OUTPUT_DIR_NAME), OUTPUT_DIR_NAME = 'fQDA_QD_results'; end
if startsWith(OUTPUT_DIR_NAME, filesep)
    OUTPUT_DIR = OUTPUT_DIR_NAME;
else
    OUTPUT_DIR = fullfile(SCRIPT_DIR, OUTPUT_DIR_NAME);
end
fig_dir = fullfile(OUTPUT_DIR, 'figures');
if ~exist(OUTPUT_DIR, 'dir'), mkdir(OUTPUT_DIR); end
if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

pool = gcp('nocreate');
if isempty(pool)
    num_workers = str2double(getenv('SLURM_CPUS_PER_TASK'));
    if isnan(num_workers) || num_workers <= 0
        num_workers = 64;
    end
    parpool('local', num_workers);
    fprintf('Parallel pool started with %d workers.\n', gcp().NumWorkers);
else
    fprintf('Using existing parallel pool with %d workers.\n', pool.NumWorkers);
end
pctRunOnAll warning('off', 'all');
warning('off', 'all');

n1 = 50; n2 = 50; n = n1 + n2;
nTest = 500; nTest1 = nTest / 2;
sigma2 = 0.01;
num_grid_points = 50;
nRep = str2double(getenv('NREP'));
if isnan(nRep) || nRep <= 0
    nRep = 100;
else
    nRep = floor(nRep);
end
grid_vec = linspace(0, 10, 50);
M_set_sparse = [5, 7];
M_set_dense = 40;
M_SET_ENV = strtrim(getenv('M_SET'));
if ~isempty(M_SET_ENV)
    vals = sscanf(strrep(strrep(M_SET_ENV, ',', ' '), ';', ' '), '%f');
    vals = vals(:).';
    vals = vals(isfinite(vals) & vals > 0);
    if isempty(vals)
        error('M_SET must contain positive numeric values, e.g. "4".');
    end
    M_set_sparse = unique(round(vals), 'stable');
    M_set_dense = M_set_sparse;
end
DESIGNS = {'regular_sparse', 'random_sparse', 'uniform'};
DESIGN_SEED_IDS = [3, 4, 5];
ACTIVE_DESIGNS_ENV = strtrim(getenv('ACTIVE_DESIGNS'));
if ~isempty(ACTIVE_DESIGNS_ENV)
    requested_designs = strtrim(strsplit(ACTIVE_DESIGNS_ENV, ','));
    design_tokens = cellfun(@lower, DESIGNS, 'UniformOutput', false);
    requested_tokens = cellfun(@lower, requested_designs, 'UniformOutput', false);
    keep_design = ismember(design_tokens, requested_tokens);
    if ~any(keep_design)
        error('ACTIVE_DESIGNS did not match any available design.');
    end
    DESIGNS = DESIGNS(keep_design);
    % Preserve the original full-design index in the random seed.  This is
    % required to reproduce the historical samples.
    DESIGN_SEED_IDS = DESIGN_SEED_IDS(keep_design);
end
nDesigns = numel(DESIGNS);

DIM_SELECTION_MODE = lower(strtrim(getenv('DIM_SELECTION_MODE')));
if isempty(DIM_SELECTION_MODE), DIM_SELECTION_MODE = 'cv'; end

% Article implementations:
%   fQDA: Wang et al., equations (10)--(12), using Fourier scores and
%         class-specific diagonal score covariance matrices.
%   QD:   Delaigle and Hall, equations (2.6)--(2.7), using class-specific
%         FPCA scores, eigenvalues, and the direct quadratic discriminant.
model_defs = cell(12, 1);
model_defs{1} = struct( ...
    'J', 3, ...
    'mu_1',    [-1; 2; -3], ...
    'mu_2',    [-1/2; 5/2; -5/2], ...
    'Sigma_1', diag([3/5, 2/5, 1/5]), ...
    'Sigma_2', diag([9/10, 1/2, 3/10]), ...
    'psi',     {{@(t) log(t+2), @(t) t, @(t) t.^3}});
model_defs{2} = struct( ...
    'J', 3, ...
    'mu_1',    [-6; 12; -18], ...
    'mu_2',    [-3; 9; -15], ...
    'Sigma_1', diag([3, 2, 1]), ...
    'Sigma_2', diag([9/2, 5/2, 3/2]), ...
    'psi',     {{@(t) log(t+2), @(t) t, @(t) t.^3}});
model_defs{3} = struct( ...
    'J', 4, ...
    'mu_1',    [1; -1; 2; -3], ...
    'mu_2',    [1/2; -1/2; 5/2; -5/2], ...
    'Sigma_1', diag([4/5, 3/5, 2/5, 1/5]), ...
    'Sigma_2', diag([1, 1, 1/2, 3/10]), ...
    'psi',     {{@(t) sin(2*pi*t), @(t) log(t+2), @(t) t, @(t) t.^3}});
model_defs{4} = struct( ...
    'J', 4, ...
    'mu_1',    [6; -6; 12; -18], ...
    'mu_2',    [3; -3; 9; -15], ...
    'Sigma_1', diag([4, 3, 2, 1]), ...
    'Sigma_2', diag([5, 5, 5/2, 3/2]), ...
    'psi',     {{@(t) sin(2*pi*t), @(t) log(t+2), @(t) t, @(t) t.^3}});
model_defs{5} = struct( ...
    'J', 12, ...
    'mu_1', [6; 8; 10; 12; 14; 16; 5; 7; 9; 11; 13; 15], ...
    'mu_2', [5; 7; 9; 11; 13; 15; -2; 1; 3; 5; 7; 9], ...
    'Sigma_1', diag([250, 200, 160, 130, 100, 80, 60, 55, 50, 45, 40, 35]), ...
    'Sigma_2', diag([245, 205, 155, 135, 105, 78, 72, 68, 64, 60, 56, 52]), ...
    'psi', {{normalized_basis(@(t) ones(size(t))), ...
              normalized_basis(@(t) sin(pi*t/10)), ...
              normalized_basis(@(t) cos(pi*t/10)), ...
              normalized_basis(@(t) t/10), ...
              normalized_basis(@(t) (10-t)/10), ...
              normalized_basis(@(t) exp(-((t-2).^2)/4)), ...
              normalized_basis(@(t) exp(-((t-4).^2)/4)), ...
              normalized_basis(@(t) exp(-((t-6).^2)/4)), ...
              normalized_basis(@(t) exp(-((t-8).^2)/4)), ...
              normalized_basis(@(t) sin(2*pi*t/10) + exp(-((t-3).^2)/6)), ...
              normalized_basis(@(t) cos(2*pi*t/10) + exp(-((t-7).^2)/6)), ...
              normalized_basis(@(t) sin(3*pi*t/10) + t/10)}});
model_defs{6} = struct( ...
    'J', 15, ...
    'mu_1', [0; 0; 0.75; 0.65; 0.95; 0.70; 0.85; 0.55; 0.50; 0.40; 0.35; 0.28; 0.24; 0.20; 0.16], ...
    'mu_2', -[0; 0; 0.75; 0.65; 0.95; 0.70; 0.85; 0.55; 0.50; 0.40; 0.35; 0.28; 0.24; 0.20; 0.16], ...
    'Sigma_1', diag([38, 27, 5, 4, 3, 2.5, 2, 3.0, 2.8, 2.6, 2.4, 2.2, 2.0, 1.8, 1.6]), ...
    'Sigma_2', diag([38, 27, 5, 4, 8, 2.5, 6, 3.0, 5.0, 2.8, 4.6, 2.6, 4.2, 2.4, 3.8]), ...
    'psi', {{@(t) ones(size(t)) / sqrt(10), ...
              @(t) sqrt(2/10) * cos(pi*t/10), ...
              @(t) sqrt(2/10) * sin(pi*t/10), ...
              @(t) sqrt(2/10) * cos(2*pi*t/10), ...
              @(t) sqrt(2/10) * sin(2*pi*t/10), ...
              @(t) sqrt(2/10) * cos(3*pi*t/10), ...
              @(t) sqrt(2/10) * sin(3*pi*t/10), ...
              @(t) sqrt(2/10) * cos(4*pi*t/10), ...
              @(t) sqrt(2/10) * sin(4*pi*t/10), ...
              @(t) sqrt(2/10) * cos(5*pi*t/10), ...
              @(t) sqrt(2/10) * sin(5*pi*t/10), ...
              @(t) sqrt(2/10) * cos(6*pi*t/10), ...
              @(t) sqrt(2/10) * sin(6*pi*t/10), ...
              @(t) sqrt(2/10) * cos(7*pi*t/10), ...
              @(t) sqrt(2/10) * sin(7*pi*t/10)}});
model_defs{7} = model_defs{5};
model_defs{8} = struct( ...
    'J', 12, ...
    'mu_1', [0; 0; 0.70; 0.60; 0.90; 0.65; 0.80; 0.50; 0.45; 0.36; 0.30; 0.24], ...
    'mu_2', -[0; 0; 0.70; 0.60; 0.90; 0.65; 0.80; 0.50; 0.45; 0.36; 0.30; 0.24], ...
    'Sigma_1', diag([32, 23, 5, 4, 3.4, 3.1, 2.9, 2.7, 2.5, 2.3, 2.1, 1.9]), ...
    'Sigma_2', diag([32, 23, 5, 4, 7.5, 3.1, 5.8, 2.9, 4.8, 2.7, 4.3, 2.5]), ...
    'psi', {{@(t) ones(size(t)) / sqrt(10), ...
              @(t) sqrt(2/10) * cos(pi*t/10), ...
              @(t) sqrt(2/10) * sin(pi*t/10), ...
              @(t) sqrt(2/10) * cos(2*pi*t/10), ...
              @(t) sqrt(2/10) * sin(2*pi*t/10), ...
              @(t) sqrt(2/10) * cos(3*pi*t/10), ...
              @(t) sqrt(2/10) * sin(3*pi*t/10), ...
              @(t) sqrt(2/10) * cos(4*pi*t/10), ...
              @(t) sqrt(2/10) * sin(4*pi*t/10), ...
              @(t) sqrt(2/10) * cos(5*pi*t/10), ...
              @(t) sqrt(2/10) * sin(5*pi*t/10), ...
              @(t) sqrt(2/10) * cos(6*pi*t/10)}});
model_defs{9} = struct( ...
    'J', 15, ...
    'mu_1', [0; 0; 0.78; 0.68; 1.00; 0.72; 0.88; 0.58; 0.52; 0.42; 0.36; 0.30; 0.25; 0.21; 0.17], ...
    'mu_2', -[0; 0; 0.78; 0.68; 1.00; 0.72; 0.88; 0.58; 0.52; 0.42; 0.36; 0.30; 0.25; 0.21; 0.17], ...
    'Sigma_1', diag([40, 28, 5.2, 4.2, 3.2, 2.6, 2.1, 3.2, 3.0, 2.8, 2.6, 2.4, 2.2, 2.0, 1.8]), ...
    'Sigma_2', diag([40, 28, 5.2, 4.2, 8.5, 2.6, 6.3, 3.2, 5.4, 3.0, 5.0, 2.8, 4.6, 2.6, 4.2]), ...
    'psi', {cat(2, {@(t) ones(size(t)) / sqrt(10), ...
              @(t) sqrt(2/10) * cos(pi*t/10), ...
              @(t) sqrt(2/10) * sin(pi*t/10), ...
              @(t) sqrt(2/10) * cos(2*pi*t/10), ...
              @(t) sqrt(2/10) * sin(2*pi*t/10), ...
              @(t) sqrt(2/10) * cos(3*pi*t/10), ...
              @(t) sqrt(2/10) * sin(3*pi*t/10)}, fourier_tail_basis(8, 4))});
model_defs{10} = struct( ...
    'J', 10, ...
    'mu_1', [0; 0; 0.15; 1.50; 0.55; 0; 0.42; 0; 0.30; 0.22], ...
    'mu_2', [0; 0; -0.15; -1.50; -0.55; 0; -0.42; 0; -0.30; -0.22], ...
    'Sigma_1', diag([12, 8, 2.4, 2.2, 2.0, 1.8, 1.6, 1.4, 1.2, 1.0]), ...
    'Sigma_2', diag([14, 9, 2.6, 2.4, 3.0, 2.2, 2.8, 2.0, 2.5, 2.3]), ...
    'psi', {{@(t) ones(size(t)) / sqrt(10), ...
              @(t) sqrt(2/10) * cos(pi*t/10), ...
              @(t) sqrt(2/10) * sin(pi*t/10), ...
              @(t) sqrt(2/10) * cos(2*pi*t/10), ...
              @(t) sqrt(2/10) * sin(2*pi*t/10), ...
              @(t) sqrt(2/10) * cos(3*pi*t/10), ...
              @(t) sqrt(2/10) * sin(3*pi*t/10), ...
              @(t) sqrt(2/10) * cos(4*pi*t/10), ...
              @(t) sqrt(2/10) * sin(4*pi*t/10), ...
              @(t) sqrt(2/10) * cos(5*pi*t/10)}});
model_defs{11} = struct( ...
    'J', 10, ...
    'mu_1', [0.05; -0.05; 0.20; 1.80; 0.65; 0; 0.48; 0.34; 0; 0.25], ...
    'mu_2', [-0.05; 0.05; -0.20; -1.80; -0.65; 0; -0.48; -0.34; 0; -0.25], ...
    'Sigma_1', diag([10, 7, 2.2, 2.0, 1.8, 1.6, 1.4, 1.2, 1.0, 0.9]), ...
    'Sigma_2', diag([13, 8, 2.5, 2.3, 2.9, 2.1, 2.7, 2.4, 1.9, 2.2]), ...
    'psi', {{@(t) ones(size(t)) / sqrt(10), ...
              @(t) sqrt(2/10) * cos(pi*t/10), ...
              @(t) sqrt(2/10) * sin(pi*t/10), ...
              @(t) sqrt(2/10) * cos(2*pi*t/10), ...
              @(t) sqrt(2/10) * sin(2*pi*t/10), ...
              @(t) sqrt(2/10) * cos(3*pi*t/10), ...
              @(t) sqrt(2/10) * sin(3*pi*t/10), ...
              @(t) sqrt(2/10) * cos(4*pi*t/10), ...
              @(t) sqrt(2/10) * sin(4*pi*t/10), ...
              @(t) sqrt(2/10) * cos(5*pi*t/10)}});
model_defs{12} = struct( ...
    'J', 12, ...
    'mu_1', [0; 0; 0.75; 0.65; 0.95; 0.70; 0.85; 0.55; 0.50; 0.40; 0.35; 0.28], ...
    'mu_2', -[0; 0; 0.75; 0.65; 0.95; 0.70; 0.85; 0.55; 0.50; 0.40; 0.35; 0.28], ...
    'Sigma_1', diag([35, 25, 5, 4, 3.5, 3.2, 3.0, 2.8, 2.6, 2.4, 2.2, 2.0]), ...
    'Sigma_2', diag([35, 25, 5, 4, 8, 3.2, 6, 3.0, 5.0, 2.8, 4.5, 2.6]), ...
    'psi', {{@(t) ones(size(t)) / sqrt(10), ...
              @(t) sqrt(2/10) * cos(pi*t/10), ...
              @(t) sqrt(2/10) * sin(pi*t/10), ...
              @(t) sqrt(2/10) * cos(2*pi*t/10), ...
              @(t) sqrt(2/10) * sin(2*pi*t/10), ...
              @(t) sqrt(2/10) * cos(3*pi*t/10), ...
              @(t) sqrt(2/10) * sin(3*pi*t/10), ...
              @(t) sqrt(2/10) * cos(4*pi*t/10), ...
              @(t) sqrt(2/10) * sin(4*pi*t/10), ...
              @(t) sqrt(2/10) * cos(5*pi*t/10), ...
              @(t) sqrt(2/10) * sin(5*pi*t/10), ...
              @(t) sqrt(2/10) * cos(6*pi*t/10)}});
ACTIVE_MODELS_ENV = strtrim(getenv('ACTIVE_MODELS'));
if isempty(ACTIVE_MODELS_ENV)
    ACTIVE_MODELS = [5, 8, 9, 12];
else
    ACTIVE_MODELS = sscanf(strrep(ACTIVE_MODELS_ENV, ',', ' '), '%d').';
    ACTIVE_MODELS = ACTIVE_MODELS(arrayfun(@(x) x >= 1 && x <= numel(model_defs) && ~isempty(model_defs{x}), ACTIVE_MODELS));
    if isempty(ACTIVE_MODELS), ACTIVE_MODELS = [5, 8, 9, 12]; end
end
nModels = numel(ACTIVE_MODELS);

results = cell(nDesigns, nModels);
for d_idx_pre = 1:nDesigns
    OBS_pre = DESIGNS{d_idx_pre};
    if strcmpi(OBS_pre, 'regular_dense')
        M_set_pre = M_set_dense;
    else
        M_set_pre = M_set_sparse;
    end
    nM_pre = numel(M_set_pre);
    for MODEL_pos_pre = 1:nModels
        MODEL_pre = ACTIVE_MODELS(MODEL_pos_pre);
        md_pre = model_defs{MODEL_pre};
        results{d_idx_pre, MODEL_pos_pre} = struct( ...
            'OBS_DESIGN', OBS_pre, 'MODEL', MODEL_pre, 'J', md_pre.J, 'M_set', M_set_pre, ...
            'uses_shared_samples', false(nM_pre, 1), ...
            'Jmax_mat', zeros(nM_pre, nRep), ...
            'risk_fqda_mat', zeros(nM_pre, nRep), ...
            'risk_qd_mat', zeros(nM_pre, nRep), ...
            'J_fqda_mat', zeros(nM_pre, nRep), ...
            'J_qd_mat', zeros(nM_pre, nRep), ...
            'ridge_fqda_mat', zeros(nM_pre, nRep), ...
            'ridge_qd_mat', zeros(nM_pre, nRep), ...
            'ridge_fqda_call_count_mat', zeros(nM_pre, nRep), ...
            'ridge_qd_call_count_mat', zeros(nM_pre, nRep), ...
            'fqda_qda_eig_class1', {cell(nM_pre, nRep)}, ...
            'fqda_qda_eig_class2', {cell(nM_pre, nRep)}, ...
            'qd_eig_class1_raw', {cell(nM_pre, nRep)}, ...
            'qd_eig_class2_raw', {cell(nM_pre, nRep)}, ...
            'true_cov_eig_class1', sort(real(eig(md_pre.Sigma_1)), 'descend'), ...
            'true_cov_eig_class2', sort(real(eig(md_pre.Sigma_2)), 'descend'), ...
            'time_fqda_mat', zeros(nM_pre, nRep), ...
            'time_qd_mat', zeros(nM_pre, nRep), ...
            'DIM_SELECTION_MODE', DIM_SELECTION_MODE, ...
            'RUN_LABEL', RUN_LABEL);
    end
end

overall_start = tic;
all_M_sorted = unique([M_set_sparse, M_set_dense]);
M_VALUES_TO_RUN_ENV = strtrim(getenv('M_VALUES_TO_RUN'));
if ~isempty(M_VALUES_TO_RUN_ENV)
    requested_M = sscanf(strrep(strrep(M_VALUES_TO_RUN_ENV, ',', ' '), ';', ' '), '%f').';
    requested_M = unique(round(requested_M(isfinite(requested_M))), 'stable');
    all_M_to_run = all_M_sorted(ismember(all_M_sorted, requested_M));
    if isempty(all_M_to_run)
        error('M_VALUES_TO_RUN did not match the canonical M sets.');
    end
else
    all_M_to_run = all_M_sorted;
end

for M_val = all_M_to_run
    fprintf('\n\n============================================================\n');
    fprintf('  fQDA and QD M = %d\n', M_val);
    fprintf('============================================================\n');

    for d_idx = 1:nDesigns
        OBS_DESIGN = DESIGNS{d_idx};
        if strcmpi(OBS_DESIGN, 'regular_dense')
            M_set = M_set_dense;
        else
            M_set = M_set_sparse;
        end
        m_idx = find(M_set == M_val);
        if isempty(m_idx), continue; end
        seed_m_idx = m_idx;
        original_sparse_index = find([4, 5, 7] == M_val, 1);
        if ~strcmpi(OBS_DESIGN, 'regular_dense') && ~isempty(original_sparse_index)
            seed_m_idx = original_sparse_index;
        end

        fprintf('\n  DESIGN = %s\n', OBS_DESIGN);
        for MODEL_pos = 1:nModels
            MODEL = ACTIVE_MODELS(MODEL_pos);
            md = model_defs{MODEL};
            J_true = md.J;
            mu_1 = md.mu_1;
            mu_2 = md.mu_2;
            Sigma_1 = md.Sigma_1;
            Sigma_2 = md.Sigma_2;
            psi = md.psi;
            M = M_val;
            use_shared_samples = ismember(M, [5, 7]) && ismember(MODEL, [5, 8, 9, 12]);
            if m_idx == 1
                M_prev = 1;
            else
                M_prev = M_set(m_idx - 1);
            end
            fprintf('    M = %d (design=%s, Model=%d) [parfor %d reps ...]\n', M, OBS_DESIGN, MODEL, nRep);
            m_start = tic;

            c_grid_bc = linspace(0, 10, num_grid_points);
            c50_bc = linspace(0, 10, 50);
            grid_vec_bc = grid_vec;
            dim_selection_mode_bc = DIM_SELECTION_MODE;
            design_seed_id_bc = DESIGN_SEED_IDS(d_idx);

            if strcmpi(OBS_DESIGN, 'yao')
                design_flag = 1;
            elseif strcmpi(OBS_DESIGN, 'regular_sparse')
                design_flag = 2;
            elseif strcmpi(OBS_DESIGN, 'regular_dense')
                design_flag = 3;
            elseif strcmpi(OBS_DESIGN, 'fixed_yao')
                design_flag = 4;
            elseif strcmpi(OBS_DESIGN, 'random_sparse')
                design_flag = 5;
            elseif strcmpi(OBS_DESIGN, 'uniform')
                design_flag = 6;
            else
                design_flag = 7;
            end

            tmp_Jmax = zeros(1, nRep);
            tmp_fqda = zeros(1, nRep);
            tmp_qd = zeros(1, nRep);
            tmp_J_fqda = zeros(1, nRep);
            tmp_J_qd = zeros(1, nRep);
            tmp_ridge_fqda = zeros(1, nRep);
            tmp_ridge_qd = zeros(1, nRep);
            tmp_ridge_fqda_call_count = zeros(1, nRep);
            tmp_ridge_qd_call_count = zeros(1, nRep);
            tmp_fqda_qda_eig_class1 = cell(1, nRep);
            tmp_fqda_qda_eig_class2 = cell(1, nRep);
            tmp_qd_eig_class1_raw = cell(1, nRep);
            tmp_qd_eig_class2_raw = cell(1, nRep);
            tmp_time_fqda = zeros(1, nRep);
            tmp_time_qd = zeros(1, nRep);

            dq = parallel.pool.DataQueue;
            progressUpdateFqdaQd(struct('action', 'reset', 'nRep', nRep, 'M', M, 'MODEL', MODEL));
            afterEach(dq, @progressUpdateFqdaQd);

            parfor rep = 1:nRep
                warning('off', 'all');
                if use_shared_samples
                    [y_cell, t_cell, true_label, ...
                        y_cell_test, t_cell_test, test_label] = ...
                        simulation_samples(MODEL, OBS_DESIGN, M, rep, 'generate');
                else
                    % Seed from the historical fQDA run.
                    rng(rep * 10000 + MODEL * 100 + seed_m_idx * 10 + design_seed_id_bc * 1000);

                    true_scores = zeros(n, J_true);
                    true_label = zeros(n, 1);
                    for ii = 1:n1
                        true_scores(ii, :) = mvnrnd(mu_1, Sigma_1); %#ok<PFBNS>
                        true_label(ii) = 1;
                    end
                    for ii = n1+1:n
                        true_scores(ii, :) = mvnrnd(mu_2, Sigma_2);
                        true_label(ii) = 2;
                    end

                    [y_cell, t_cell] = simulate_sparse_curves(true_scores, psi, design_flag, M, M_prev, ...
                        sigma2, c_grid_bc, c50_bc, num_grid_points);

                    test_scores = zeros(nTest, J_true);
                    test_label = zeros(nTest, 1);
                    for ii = 1:nTest1
                        test_scores(ii, :) = mvnrnd(mu_1, Sigma_1); %#ok<PFBNS>
                        test_label(ii) = 1;
                    end
                    for ii = nTest1+1:nTest
                        test_scores(ii, :) = mvnrnd(mu_2, Sigma_2);
                        test_label(ii) = 2;
                    end
                    [y_cell_test, t_cell_test] = simulate_sparse_curves(test_scores, psi, design_flag, M, M_prev, ...
                        sigma2, c_grid_bc, c50_bc, num_grid_points);
                end

                Jmax_rep = J_true;
                tmp_Jmax(rep) = Jmax_rep;

                t_fqda = tic;
                % Restore the published run's candidate cap.
                Jcand_fqda = 1:max(1, min([M, num_grid_points, J_true]));
                if strcmpi(dim_selection_mode_bc, 'true')
                    J_fqda = min(J_true, max(Jcand_fqda));
                else
                    J_fqda = selectJ_fqda_cv(y_cell, t_cell, true_label, ...
                        Jcand_fqda, 10);
                end
                zeta_all = fourier_coef_from_cells(y_cell, t_cell, J_fqda, 10);
                fqda_model = fit_article_fqda(zeta_all, true_label);
                fqda_eig1 = fqda_model.lambda{1};
                fqda_eig2 = fqda_model.lambda{2};
                zeta_test = fourier_coef_from_cells(y_cell_test, t_cell_test, J_fqda, 10);
                pred_fqda = predict_article_fqda(fqda_model, zeta_test);
                fqda_used_ridge = false;
                fqda_ridge_call_count = 0;
                r_fqda = mean(pred_fqda ~= test_label);
                elapsed_fqda = toc(t_fqda);

                if use_shared_samples
                    % Regenerate QD's data without changing its validation draws.
                    qd_rng = rng;
                    [y_cell, t_cell, true_label, ...
                        y_cell_test, t_cell_test, test_label] = ...
                        simulation_samples(MODEL, OBS_DESIGN, M, rep, 'generate');
                    rng(qd_rng);
                end
                t_qd = tic;
                if design_flag == 3
                    % In the article's regular-grid setting, use the
                    % observed sampling grid itself.
                    tg_qd = t_cell{1}(:);
                else
                    % Common numerical grid for functional inner products
                    % when the simulation design is irregular.
                    tg_qd = grid_vec_bc(:);
                end
                Tg = numel(tg_qd);
                idx_c0 = find(true_label == 1);
                idx_c1 = find(true_label == 2);
                n_k0 = numel(idx_c0);
                n_k1 = numel(idx_c1);
                X0_mat = zeros(Tg, n_k0);
                X1_mat = zeros(Tg, n_k1);
                for qq = 1:n_k0
                    ipat = idx_c0(qq);
                    to = t_cell{ipat}(:);
                    yo = y_cell{ipat}(:);
                    [to, ord_s] = sort(to);
                    yo = yo(ord_s);
                    [to, iu] = unique(to, 'stable');
                    yo = yo(iu);
                    X0_mat(:, qq) = interp1(to, yo, tg_qd, 'linear', 'extrap');
                end
                for qq = 1:n_k1
                    ipat = idx_c1(qq);
                    to = t_cell{ipat}(:);
                    yo = y_cell{ipat}(:);
                    [to, ord_s] = sort(to);
                    yo = yo(ord_s);
                    [to, iu] = unique(to, 'stable');
                    yo = yo(iu);
                    X1_mat(:, qq) = interp1(to, yo, tg_qd, 'linear', 'extrap');
                end
                [d0_raw, ~, ~, ~, rank0_qd] = article_cov_eigendecomp(X0_mat, tg_qd);
                [d1_raw, ~, ~, ~, rank1_qd] = article_cov_eigendecomp(X1_mat, tg_qd);
                X_qd_all = [X0_mat, X1_mat];
                y_qd_all = [ones(n_k0, 1); 2 * ones(n_k1, 1)];
                % Restrict CV to the true data-generating dimension.
                Jmax_qd = min([rank0_qd, rank1_qd, n_k0 - 2, n_k1 - 2, J_true]);
                Jcand_qd = 1:max(0, Jmax_qd);
                if isempty(Jcand_qd)
                    j0_qd = 0;
                elseif strcmpi(dim_selection_mode_bc, 'true')
                    j0_qd = min(J_true, max(Jcand_qd));
                else
                    j0_qd = selectJ_qd_cv(X_qd_all, y_qd_all, Jcand_qd, tg_qd);
                end
                J_qd = j0_qd;
                pred_qd = zeros(nTest, 1);
                if J_qd < 1
                    pred_qd(:) = 1;
                    qd_used_ridge = false;
                    r_qd = mean(pred_qd ~= test_label);
                else
                    X_qd_test = zeros(Tg, nTest);
                    for ip = 1:nTest
                        to = t_cell_test{ip}(:);
                        yo = y_cell_test{ip}(:);
                        [to, ord_s] = sort(to);
                        yo = yo(ord_s);
                        [to, iu] = unique(to, 'stable');
                        yo = yo(iu);
                        X_qd_test(:, ip) = interp1(to, yo, tg_qd, 'linear', 'extrap');
                    end
                    qd_model = fit_article_qd(X_qd_all, y_qd_all, J_qd, tg_qd);
                    pred_qd = predict_article_qd(qd_model, X_qd_test);
                    qd_used_ridge = false;
                    r_qd = mean(pred_qd ~= test_label);
                end
                qd_ridge_call_count = 0;
                elapsed_qd = toc(t_qd);

                tmp_fqda(rep) = r_fqda;
                tmp_qd(rep) = r_qd;
                tmp_J_fqda(rep) = J_fqda;
                tmp_J_qd(rep) = J_qd;
                tmp_ridge_fqda(rep) = double(fqda_used_ridge);
                tmp_ridge_qd(rep) = double(qd_used_ridge);
                tmp_ridge_fqda_call_count(rep) = fqda_ridge_call_count;
                tmp_ridge_qd_call_count(rep) = qd_ridge_call_count;
                tmp_fqda_qda_eig_class1{rep} = fqda_eig1;
                tmp_fqda_qda_eig_class2{rep} = fqda_eig2;
                tmp_qd_eig_class1_raw{rep} = d0_raw;
                tmp_qd_eig_class2_raw{rep} = d1_raw;
                tmp_time_fqda(rep) = elapsed_fqda;
                tmp_time_qd(rep) = elapsed_qd;

                send(dq, struct('action', 'rep_done', 'rep', rep, 'nRep', nRep, ...
                    'M', M, 'MODEL', MODEL, 'r_fqda', r_fqda, 'r_qd', r_qd));
            end

            res = results{d_idx, MODEL_pos};
            res.uses_shared_samples(m_idx) = use_shared_samples;
            res.Jmax_mat(m_idx, :) = tmp_Jmax;
            res.risk_fqda_mat(m_idx, :) = tmp_fqda;
            res.risk_qd_mat(m_idx, :) = tmp_qd;
            res.J_fqda_mat(m_idx, :) = tmp_J_fqda;
            res.J_qd_mat(m_idx, :) = tmp_J_qd;
            res.ridge_fqda_mat(m_idx, :) = tmp_ridge_fqda;
            res.ridge_qd_mat(m_idx, :) = tmp_ridge_qd;
            res.ridge_fqda_call_count_mat(m_idx, :) = tmp_ridge_fqda_call_count;
            res.ridge_qd_call_count_mat(m_idx, :) = tmp_ridge_qd_call_count;
            res.fqda_qda_eig_class1(m_idx, :) = tmp_fqda_qda_eig_class1;
            res.fqda_qda_eig_class2(m_idx, :) = tmp_fqda_qda_eig_class2;
            res.qd_eig_class1_raw(m_idx, :) = tmp_qd_eig_class1_raw;
            res.qd_eig_class2_raw(m_idx, :) = tmp_qd_eig_class2_raw;
            res.time_fqda_mat(m_idx, :) = tmp_time_fqda;
            res.time_qd_mat(m_idx, :) = tmp_time_qd;
            results{d_idx, MODEL_pos} = res;

            fprintf('    done in %.1fs | fQDA=%.4f QD=%.4f\n', toc(m_start), mean(tmp_fqda), mean(tmp_qd));
        end
    end

    ckpt_file = fullfile(OUTPUT_DIR, sprintf('terminal_fqda_qd_checkpoint_M%d.mat', M_val));
    save(ckpt_file, 'results', 'DESIGNS', 'M_set_sparse', 'M_set_dense', ...
        'nRep', 'model_defs', ...
        'RUN_LABEL', 'DIM_SELECTION_MODE', 'ACTIVE_MODELS', 'nModels', ...
        'DESIGN_SEED_IDS', 'all_M_to_run');
    fprintf('\n  >> Checkpoint saved: %s\n', ckpt_file);
end

save_file = fullfile(OUTPUT_DIR, 'terminal_fqda_qd_results_all.mat');
save(save_file, 'results', 'DESIGNS', 'M_set_sparse', 'M_set_dense', ...
    'nRep', 'model_defs', ...
    'RUN_LABEL', 'DIM_SELECTION_MODE', 'ACTIVE_MODELS', 'nModels', ...
    'DESIGN_SEED_IDS', 'all_M_to_run');
fprintf('\nAll fQDA and QD results saved to %s\n', save_file);

plot_fqda_qd_results(results, DESIGNS, fig_dir);

fprintf('\n\n===== Summary terminal_fqda_qd_trueJmax_M57 (mean +/- std over %d reps) =====\n', nRep);
for d_idx = 1:nDesigns
    fprintf('\n====== Design: %s ======\n', DESIGNS{d_idx});
    for MODEL_pos = 1:nModels
        res = results{d_idx, MODEL_pos};
        fprintf('\n  Model %d:\n', res.MODEL);
        for mi = 1:numel(res.M_set)
            fprintf('    M = %3d: fQDA=%.4f+-%.4f | QD=%.4f+-%.4f | Jf %.2f Jq %.2f\n', ...
                res.M_set(mi), ...
                mean(res.risk_fqda_mat(mi,:), 'omitnan'), std(res.risk_fqda_mat(mi,:), 'omitnan'), ...
                mean(res.risk_qd_mat(mi,:), 'omitnan'), std(res.risk_qd_mat(mi,:), 'omitnan'), ...
                mean(res.J_fqda_mat(mi,:), 'omitnan'), mean(res.J_qd_mat(mi,:), 'omitnan'));
        end
    end
end

total_elapsed = toc(overall_start);
fprintf('\n===== Script completed. Total runtime: %.1f min (%.2f hr) =====\n', ...
    total_elapsed / 60, total_elapsed / 3600);


function basis_fun = normalized_basis(raw_fun)
norm_grid = linspace(0, 10, 2001);
raw_vals = raw_fun(norm_grid);
norm_val = sqrt(trapz(norm_grid, raw_vals .^ 2));
if norm_val <= eps
    error('Cannot normalize a zero basis function.');
end
basis_fun = @(t) raw_fun(t) ./ norm_val;
end

function basis = fourier_tail_basis(n_tail, start_freq)
basis = cell(1, n_tail);
freq = start_freq;
for jj = 1:n_tail
    if mod(jj, 2) == 1
        basis{jj} = @(t) sqrt(2/10) * cos(freq*pi*t/10);
    else
        basis{jj} = @(t) sqrt(2/10) * sin(freq*pi*t/10);
        freq = freq + 1;
    end
end
end

function [y_cell, t_cell] = simulate_sparse_curves(scores, psi, design_flag, M, M_prev, sigma2, c_grid, c50, num_grid_points)
nObs = size(scores, 1);
J_true = size(scores, 2);
y_cell = cell(1, nObs);
t_cell = cell(1, nObs);
e_jit = normrnd(0, sqrt(0.1), 1, 50);
s_raw = c50 + e_jit;
s_raw(s_raw < 0) = 0;
s_raw(s_raw > 10) = 10;
s_pool = s_raw(2:end-1);
s_pool_fixed = s_raw(2:end);
for ii = 1:nObs
    if design_flag == 3
        t_obs = linspace(10/M, 10, M);
    elseif design_flag == 2
        idx_s = randperm(num_grid_points, M);
        t_obs = sort(c_grid(idx_s));
    elseif design_flag == 1
        m_i = randi([M_prev + 1, M]);
        idx_s = randperm(numel(s_pool), m_i);
        t_obs = sort(s_pool(idx_s));
        while numel(unique(t_obs)) < 2
            idx_s = randperm(numel(s_pool), m_i);
            t_obs = sort(s_pool(idx_s));
        end
    elseif design_flag == 4
        m_i = M;
        idx_s = randperm(numel(s_pool_fixed), m_i);
        t_obs = sort(s_pool_fixed(idx_s));
        while numel(unique(t_obs)) < 2
            idx_s = randperm(numel(s_pool_fixed), m_i);
            t_obs = sort(s_pool_fixed(idx_s));
        end
    elseif design_flag == 5
        m_i = randi([2, M]);
        idx_s = randperm(num_grid_points, m_i);
        t_obs = sort(c_grid(idx_s));
    else
        t_obs = sort(rand(1, M) * 10);
    end
    X_true = zeros(size(t_obs));
    for jj = 1:J_true
        X_true = X_true + scores(ii, jj) * psi{jj}(t_obs);
    end
    y_cell{ii} = X_true + normrnd(0, sqrt(sigma2), size(t_obs));
    t_cell{ii} = t_obs;
end
end

function J_best = selectJ_fqda_cv(y_cell, t_cell, labels, J_candidates, L_fqda)
if isempty(J_candidates)
    J_best = 1;
    return;
end
maxJ = max(J_candidates);
coef_all = fourier_coef_from_cells(y_cell, t_cell, maxJ, L_fqda);
n = numel(labels);
classes = unique(labels(:))';
prior = arrayfun(@(c) sum(labels == c) / n, classes);
losses = inf(numel(J_candidates), 1);
error_count = zeros(numel(J_candidates), 1);
valid_count = zeros(numel(J_candidates), 1);
for ii = 1:n
    tr = true(n, 1);
    tr(ii) = false;
    component_cost = inf(numel(classes), maxJ);
    validJ = maxJ;
    for cc = 1:numel(classes)
        Xi = coef_all(tr & labels == classes(cc), :);
        mu = mean(Xi, 1);
        lambda = mean((Xi - mu) .^ 2, 1);
        first_bad = find(~isfinite(lambda) | lambda <= 0, 1);
        if ~isempty(first_bad)
            validJ = min(validJ, first_bad - 1);
        end
        lambda_safe = lambda;
        lambda_safe(lambda_safe <= 0 | ~isfinite(lambda_safe)) = NaN;
        component_cost(cc, :) = ...
            (coef_all(ii, :) - mu) .^ 2 ./ lambda_safe + log(lambda_safe);
    end
    cumulative_cost = cumsum(component_cost, 2) - 2 * log(prior(:));
    for jj = 1:numel(J_candidates)
        Jc = J_candidates(jj);
        if Jc <= validJ
            [~, pred_idx] = min(cumulative_cost(:, Jc));
            error_count(jj) = error_count(jj) + (classes(pred_idx) ~= labels(ii));
            valid_count(jj) = valid_count(jj) + 1;
        end
    end
end
supported = valid_count == n;
losses(supported) = error_count(supported) / n;
[~, idx] = min(losses);
J_best = J_candidates(idx);
end

function coef = fourier_coef_from_cells(y_cell_sub, t_cell_sub, nB, L_fqda)
nObs = numel(y_cell_sub);
coef = zeros(nObs, nB);
for ii = 1:nObs
    t_i = t_cell_sub{ii}(:);
    y_i = y_cell_sub{ii}(:);
    m_i = numel(t_i);
    B_i = zeros(m_i, nB);
    for jj = 1:nB
        if jj == 1
            B_i(:, jj) = 1 / sqrt(L_fqda);
        elseif mod(jj, 2) == 0
            k = jj / 2;
            B_i(:, jj) = sqrt(2 / L_fqda) * cos(2 * pi * k * t_i / L_fqda);
        else
            k = (jj - 1) / 2;
            B_i(:, jj) = sqrt(2 / L_fqda) * sin(2 * pi * k * t_i / L_fqda);
        end
    end
    % On [0,L], this is the rescaled version of M^{-1}B'X in
    % Wang et al. (10); for an equally spaced grid it is the discrete
    % Fourier projection, and for irregular uniform times its natural
    % numerical-integration analogue.
    coef(ii, :) = (L_fqda / m_i) * (B_i' * y_i);
end
end

function mdl = fit_article_fqda(X, labels)
% Plug-in sFQDA in Wang et al., equations (11)--(12).
classes = unique(labels(:))';
mdl.classes = classes(:);
mdl.mu = cell(numel(classes), 1);
mdl.lambda = cell(numel(classes), 1);
mdl.prior = zeros(numel(classes), 1);
for cc = 1:numel(classes)
    Xi = X(labels(:) == classes(cc), :);
    mdl.mu{cc} = mean(Xi, 1);
    mdl.lambda{cc} = mean((Xi - mdl.mu{cc}) .^ 2, 1);
    if any(~isfinite(mdl.lambda{cc}) | mdl.lambda{cc} <= 0)
        error('Article fQDA requires strictly positive estimated score variances.');
    end
    mdl.prior(cc) = size(Xi, 1) / size(X, 1);
end
end

function pred = predict_article_fqda(mdl, X)
% Minimizing this cost is algebraically identical to the sign rule in
% Wang et al. (12), including the empirical-prior term.
cost = zeros(size(X, 1), numel(mdl.classes));
for cc = 1:numel(mdl.classes)
    lambda = mdl.lambda{cc};
    cost(:, cc) = sum((X - mdl.mu{cc}) .^ 2 ./ lambda + log(lambda), 2) ...
        - 2 * log(mdl.prior(cc));
end
[~, idx] = min(cost, [], 2);
pred = mdl.classes(idx);
end

function J_best = selectJ_qd_cv(X_all, y_all, J_candidates, t_grid)
if isempty(J_candidates)
    J_best = 0;
    return;
end
n = numel(y_all);
classes = unique(y_all(:))';
prior = arrayfun(@(c) sum(y_all == c) / n, classes);
maxJ = max(J_candidates);
losses = inf(numel(J_candidates), 1);
error_count = zeros(numel(J_candidates), 1);
valid_count = zeros(numel(J_candidates), 1);
for ii = 1:n
    tr = true(n, 1);
    tr(ii) = false;
    component_cost = inf(numel(classes), maxJ);
    validJ = maxJ;
    for cc = 1:numel(classes)
        Xc = X_all(:, tr & y_all == classes(cc));
        [lambda, V, mu, sqrtw, positive_rank] = ...
            article_cov_eigendecomp(Xc, t_grid);
        validJ = min(validJ, positive_rank);
        Juse = min(maxJ, positive_rank);
        if Juse > 0
            scores = V(:, 1:Juse)' * (sqrtw .* (X_all(:, ii) - mu));
            component_cost(cc, 1:Juse) = ...
                (scores .^ 2 ./ lambda(1:Juse) + log(lambda(1:Juse))).';
        end
    end
    cumulative_cost = cumsum(component_cost, 2) - 2 * log(prior(:));
    for jj = 1:numel(J_candidates)
        Jc = J_candidates(jj);
        if Jc <= validJ
            [~, pred_idx] = min(cumulative_cost(:, Jc));
            error_count(jj) = error_count(jj) + (classes(pred_idx) ~= y_all(ii));
            valid_count(jj) = valid_count(jj) + 1;
        end
    end
end
supported = valid_count == n;
losses(supported) = error_count(supported) / n;
[~, idx] = min(losses);
J_best = J_candidates(idx);
end

function mdl = fit_article_qd(X, labels, J, t_grid)
% Direct functional QD classifier in Delaigle and Hall (2.6)--(2.7).
classes = unique(labels(:))';
mdl.classes = classes(:);
mdl.J = J;
mdl.mu = cell(numel(classes), 1);
mdl.V = cell(numel(classes), 1);
mdl.lambda = cell(numel(classes), 1);
mdl.sqrtw = cell(numel(classes), 1);
mdl.prior = zeros(numel(classes), 1);
for cc = 1:numel(classes)
    Xc = X(:, labels(:) == classes(cc));
    [lambda, V, mu, sqrtw, positive_rank] = ...
        article_cov_eigendecomp(Xc, t_grid);
    if J > positive_rank
        error('Article QD requested J=%d but class %g has rank %d.', ...
            J, classes(cc), positive_rank);
    end
    mdl.mu{cc} = mu;
    mdl.V{cc} = V(:, 1:J);
    mdl.lambda{cc} = lambda(1:J);
    mdl.sqrtw{cc} = sqrtw;
    mdl.prior(cc) = size(Xc, 2) / size(X, 2);
end
end

function pred = predict_article_qd(mdl, X)
% T_k(X|J) - 2 log(pi_k); choosing its minimum is exactly the
% Delaigle--Hall rule T_0-T_1+w with w=-2log(pi_0/pi_1).
cost = zeros(size(X, 2), numel(mdl.classes));
for cc = 1:numel(mdl.classes)
    scores = mdl.V{cc}' * (mdl.sqrtw{cc} .* (X - mdl.mu{cc}));
    lambda = mdl.lambda{cc};
    cost(:, cc) = sum(scores .^ 2 ./ lambda + log(lambda), 1).' ...
        - 2 * log(mdl.prior(cc));
end
[~, idx] = min(cost, [], 2);
pred = mdl.classes(idx);
end

function [lambda, V, mu, sqrtw, positive_rank] = article_cov_eigendecomp(X, t_grid)
% Spectral decomposition of the empirical covariance operator using the
% trapezoidal L2 inner product on the represented functional interval.
mu = mean(X, 2);
Xc = X - mu;
K = (Xc * Xc') / size(X, 2);
w = functional_trapezoid_weights(t_grid);
sqrtw = sqrt(w);
A = (sqrtw * sqrtw.') .* K;
A = (A + A.') / 2;
[V, D] = eig(A);
lambda = real(diag(D));
[lambda, order] = sort(lambda, 'descend');
V = real(V(:, order));
if isempty(lambda)
    positive_rank = 0;
else
    tol = max(size(A)) * eps(max(abs(lambda(1)), 1));
    positive_rank = sum(lambda > tol);
end
end

function w = functional_trapezoid_weights(t_grid)
t = t_grid(:);
if numel(t) < 2 || any(diff(t) <= 0)
    error('The functional grid must contain at least two increasing points.');
end
w = zeros(size(t));
w(1) = (t(2) - t(1)) / 2;
w(end) = (t(end) - t(end - 1)) / 2;
if numel(t) > 2
    w(2:end-1) = (t(3:end) - t(1:end-2)) / 2;
end
end

function progressUpdateFqdaQd(msg)
persistent completed_count total_rep progress_tic current_M current_MODEL
if isfield(msg, 'action') && strcmp(msg.action, 'reset')
    completed_count = 0;
    total_rep = msg.nRep;
    progress_tic = tic;
    current_M = msg.M;
    current_MODEL = msg.MODEL;
    return;
end
if ~(isfield(msg, 'action') && strcmp(msg.action, 'rep_done')), return; end
completed_count = completed_count + 1;
fprintf('      [%s] rep %3d/%d done (M=%d, Model=%d) | fQDA=%.4f QD=%.4f\n', ...
    datestr(now, 'HH:MM:SS'), msg.rep, msg.nRep, msg.M, msg.MODEL, msg.r_fqda, msg.r_qd);
if mod(completed_count, 10) == 0 || completed_count == total_rep
    elapsed_sec = toc(progress_tic);
    avg_sec_per_rep = elapsed_sec / max(completed_count, 1);
    eta_sec = (total_rep - completed_count) * avg_sec_per_rep;
    eta_clock = datestr(now + eta_sec / 86400, 'HH:MM:SS');
    fprintf(['      ---- summary: %d/%d reps finished (M=%d, Model=%d) | ', ...
        'elapsed=%.1f min | avg=%.2f s/rep | ETA in %.1f min (~%s) ----\n'], ...
        completed_count, total_rep, current_M, current_MODEL, ...
        elapsed_sec / 60, avg_sec_per_rep, eta_sec / 60, eta_clock);
end
end

function plot_fqda_qd_results(results, DESIGNS, fig_dir)
nModels = size(results, 2);
nPlotCols = min(3, nModels);
nPlotRows = ceil(nModels / nPlotCols);
for d_idx = 1:numel(DESIGNS)
    fig = figure('Visible', 'off', 'Position', [50 50 1500 900], 'Name', DESIGNS{d_idx});
    for MODEL_pos = 1:nModels
        ax = subplot(nPlotRows, nPlotCols, MODEL_pos);
        hold(ax, 'on');
        res = results{d_idx, MODEL_pos};
        M_set = res.M_set;
        xCenters = 1:numel(M_set);
        for mi = 1:numel(M_set)
            bp = boxplot(ax, res.risk_fqda_mat(mi, :)', ...
                'Positions', xCenters(mi) - 0.16, 'Widths', 0.25, 'Colors', [0, 0.35, 0.75]);
            set(findobj(bp, 'type', 'line'), 'LineWidth', 1.3);
            bp = boxplot(ax, res.risk_qd_mat(mi, :)', ...
                'Positions', xCenters(mi) + 0.16, 'Widths', 0.25, 'Colors', [0.85, 0.35, 0.05]);
            set(findobj(bp, 'type', 'line'), 'LineWidth', 1.3);
            text(ax, xCenters(mi) - 0.16, 0.965, sprintf('J=%.0f', median(res.J_fqda_mat(mi, :), 'omitnan')), ...
                'Color', [0, 0.35, 0.75], 'FontSize', 7, 'HorizontalAlignment', 'center');
            text(ax, xCenters(mi) + 0.16, 0.92, sprintf('J=%.0f', median(res.J_qd_mat(mi, :), 'omitnan')), ...
                'Color', [0.85, 0.35, 0.05], 'FontSize', 7, 'HorizontalAlignment', 'center');
        end
        plot(ax, NaN, NaN, '-', 'Color', [0, 0.35, 0.75], 'LineWidth', 1.3, 'DisplayName', 'fQDA');
        plot(ax, NaN, NaN, '-', 'Color', [0.85, 0.35, 0.05], 'LineWidth', 1.3, 'DisplayName', 'QD');
        legend(ax, 'Location', 'best', 'FontSize', 7);
        set(ax, 'XTick', xCenters);
        set(ax, 'XTickLabel', arrayfun(@num2str, M_set, 'UniformOutput', false));
        xlabel(ax, 'M');
        ylabel(ax, 'Misclassification rate');
        title(ax, sprintf('%s | Model %d | fQDA and QD', DESIGNS{d_idx}, res.MODEL), 'FontSize', 9);
        ylim(ax, [0 1]);
        grid(ax, 'on');
        box(ax, 'on');
        hold(ax, 'off');
    end
    saveas(fig, fullfile(fig_dir, sprintf('terminal_fqda_qd_%s.png', DESIGNS{d_idx})));
    close(fig);
end
end
