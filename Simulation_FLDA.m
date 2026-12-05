%% ========================================================================
%  Terminal simulation: FLDA only
%  q selected by fold-wise validation likelihood
%% ========================================================================

clear; clc; close all;
setenv('LANG', 'en_US.UTF-8');

SCRIPT_DIR = fileparts(mfilename('fullpath'));
if isempty(SCRIPT_DIR), SCRIPT_DIR = pwd; end
addpath(SCRIPT_DIR, '-begin');

FLDA_PATH = strtrim(getenv('FLDA_PATH'));
if isempty(FLDA_PATH), FLDA_PATH = fullfile(SCRIPT_DIR, 'FLDA'); end
FDAM_PATH = strtrim(getenv('FDAM_PATH'));
if isempty(FDAM_PATH), FDAM_PATH = fullfile(SCRIPT_DIR, 'fdaM'); end
if ~isfolder(FLDA_PATH), error('FLDA_PATH does not exist: %s', FLDA_PATH); end
if ~isfolder(FDAM_PATH), error('FDAM_PATH does not exist: %s', FDAM_PATH); end
addpath(genpath(FDAM_PATH), '-begin');
addpath(FLDA_PATH, '-begin');

RUN_LABEL = getenv('RUN_LABEL');
if isempty(RUN_LABEL), RUN_LABEL = 'terminal_flda_likelihood_trueJmax_M578912_M4'; end
OUTPUT_DIR_NAME = getenv('OUTPUT_DIR_NAME');
if isempty(OUTPUT_DIR_NAME), OUTPUT_DIR_NAME = 'FLDA_results'; end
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
        num_workers = 16;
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
M_set_dense = [5, 7];
M_SET_ENV = strtrim(getenv('M_SET'));
if ~isempty(M_SET_ENV)
    vals = sscanf(strrep(M_SET_ENV, ',', ' '), '%f').';
    vals = vals(vals > 0);
    if ~isempty(vals)
        M_set_sparse = unique(round(vals), 'stable');
        M_set_dense = M_set_sparse;
    end
end
% Table 1 sparse designs for the FLDA baseline.
DESIGNS = {'regular_sparse', 'random_sparse', 'uniform'};
ORIGINAL_DESIGNS = {'yao', 'regular_sparse', 'random_sparse', 'uniform'};
nDesigns = numel(DESIGNS);

model_defs = make_model_defs();
ACTIVE_MODELS_ENV = strtrim(getenv('ACTIVE_MODELS'));
if isempty(ACTIVE_MODELS_ENV)
    ACTIVE_MODELS = [5, 8, 9, 12];
else
    ACTIVE_MODELS = sscanf(strrep(ACTIVE_MODELS_ENV, ',', ' '), '%d').';
    ACTIVE_MODELS = ACTIVE_MODELS(arrayfun(@(x) x >= 1 && x <= numel(model_defs) && ~isempty(model_defs{x}), ACTIVE_MODELS));
    if isempty(ACTIVE_MODELS), ACTIVE_MODELS = [5, 8, 9, 12]; end
end
nModels = numel(ACTIVE_MODELS);

FLDA_Q_SELECTION_MODE = 'likelihood';
flda_norder_fixed = 4;
flda_p_fixed = 2;
flda_h_fixed = 1;

results = cell(nDesigns, nModels);
for d_idx_pre = 1:nDesigns
    OBS_pre = DESIGNS{d_idx_pre};
    if strcmpi(OBS_pre, 'regular_dense') || strcmpi(OBS_pre, 'uniform')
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
            'risk_flda_mat', zeros(nM_pre, nRep), ...
            'J_flda_mat', zeros(nM_pre, nRep), ...
            'flda_latent_cov_eig', {cell(nM_pre, nRep)}, ...
            'flda_grid_cov_eig', {cell(nM_pre, nRep)}, ...
            'true_cov_eig_class1', sort(real(eig(md_pre.Sigma_1)), 'descend'), ...
            'true_cov_eig_class2', sort(real(eig(md_pre.Sigma_2)), 'descend'), ...
            'time_flda_mat', zeros(nM_pre, nRep), ...
            'FLDA_Q_SELECTION_MODE', FLDA_Q_SELECTION_MODE, ...
            'RUN_LABEL', RUN_LABEL);
    end
end

overall_start = tic;
all_M_sorted = unique([M_set_sparse, M_set_dense]);

for M_val = all_M_sorted
    fprintf('\n\n============================================================\n');
    fprintf('  FLDA likelihood-q M = %d\n', M_val);
    fprintf('============================================================\n');

    for d_idx = 1:nDesigns
        OBS_DESIGN = DESIGNS{d_idx};
        if strcmpi(OBS_DESIGN, 'regular_dense') || strcmpi(OBS_DESIGN, 'uniform')
            M_set = M_set_dense;
        else
            M_set = M_set_sparse;
        end
        m_idx = find(M_set == M_val);
        if isempty(m_idx), continue; end
        seed_m_idx = find([5, 7] == M_val, 1);
        if isempty(seed_m_idx), seed_m_idx = m_idx; end
        design_seed_id = find(strcmp(ORIGINAL_DESIGNS, OBS_DESIGN), 1);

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
            design_flag = design_to_flag(OBS_DESIGN);
            flda_norder_fixed_bc = min(flda_norder_fixed, max(1, J_true - 1));
            flda_q_candidates_bc = (flda_norder_fixed_bc + 1):J_true;
            flda_h_fixed_bc = flda_h_fixed;
            flda_p_fixed_bc = flda_p_fixed;

            tmp_flda = zeros(1, nRep);
            tmp_J_flda = zeros(1, nRep);
            tmp_flda_latent_cov_eig = cell(1, nRep);
            tmp_flda_grid_cov_eig = cell(1, nRep);
            tmp_time_flda = zeros(1, nRep);

            dq = parallel.pool.DataQueue;
            progressUpdateFlda(struct('action', 'reset', 'nRep', nRep, 'M', M, 'MODEL', MODEL));
            afterEach(dq, @progressUpdateFlda);

            parfor rep = 1:nRep
                warning('off', 'all');
                addpath(genpath(FDAM_PATH), '-begin');
                addpath(FLDA_PATH, '-begin');
                rng(rep * 10000 + MODEL * 100 + seed_m_idx * 10 + design_seed_id * 1000);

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

                t_flda = tic;
                flda_in = build_flda_input(y_cell, t_cell, true_label, 1:n, grid_vec_bc);
                J_flda = selectQ_flda_cv(y_cell, t_cell, true_label, ...
                    flda_q_candidates_bc, grid_vec_bc, flda_norder_fixed_bc, ...
                    flda_h_fixed_bc, flda_p_fixed_bc);
                flda_nbreaks_cv = J_flda - flda_norder_fixed_bc + 2;
                [flda_par, flda_vars, flda_S, flda_FullS, flda_like] = ...
                    fldafit(flda_in, flda_norder_fixed_bc, flda_nbreaks_cv, ...
                    flda_h_fixed_bc, flda_p_fixed_bc, 0.0, numel(grid_vec_bc), grid_vec_bc, 1e-6);
                [flda_latent_eig, flda_grid_eig] = flda_cov_eigs(flda_par, flda_FullS);
                flda_in_test = build_flda_input(y_cell_test, t_cell_test, test_label, 1:nTest, grid_vec_bc);
                [~, ~, class_pred] = ...
                    fldapred(flda_par, flda_vars, flda_S, flda_FullS, flda_like, flda_in_test);
                r_flda = mean(class_pred(:) ~= test_label);
                elapsed_flda = toc(t_flda);

                tmp_flda(rep) = r_flda;
                tmp_J_flda(rep) = J_flda;
                tmp_flda_latent_cov_eig{rep} = flda_latent_eig;
                tmp_flda_grid_cov_eig{rep} = flda_grid_eig;
                tmp_time_flda(rep) = elapsed_flda;

                send(dq, struct('action', 'rep_done', 'rep', rep, 'nRep', nRep, ...
                    'M', M, 'MODEL', MODEL, 'r_flda', r_flda, 'J_flda', J_flda));
            end

            res = results{d_idx, MODEL_pos};
            res.risk_flda_mat(m_idx, :) = tmp_flda;
            res.J_flda_mat(m_idx, :) = tmp_J_flda;
            res.flda_latent_cov_eig(m_idx, :) = tmp_flda_latent_cov_eig;
            res.flda_grid_cov_eig(m_idx, :) = tmp_flda_grid_cov_eig;
            res.time_flda_mat(m_idx, :) = tmp_time_flda;
            results{d_idx, MODEL_pos} = res;

            fprintf('    done in %.1fs | FLDA=%.4f | q=%.2f\n', ...
                toc(m_start), mean(tmp_flda), mean(tmp_J_flda));
        end
    end

    ckpt_file = fullfile(OUTPUT_DIR, sprintf('terminal_flda_likelihood_checkpoint_M%d.mat', M_val));
    save(ckpt_file, 'results', 'DESIGNS', 'M_set_sparse', 'M_set_dense', ...
        'nRep', 'model_defs', 'RUN_LABEL', 'FLDA_Q_SELECTION_MODE', ...
        'flda_norder_fixed', 'flda_p_fixed', 'flda_h_fixed', 'ACTIVE_MODELS', 'nModels');
    fprintf('\n  >> Checkpoint saved: %s\n', ckpt_file);
end

save_file = fullfile(OUTPUT_DIR, 'terminal_flda_likelihood_results_all.mat');
save(save_file, 'results', 'DESIGNS', 'M_set_sparse', 'M_set_dense', ...
    'nRep', 'model_defs', 'RUN_LABEL', 'FLDA_Q_SELECTION_MODE', ...
    'flda_norder_fixed', 'flda_p_fixed', 'flda_h_fixed', 'ACTIVE_MODELS', 'nModels');
fprintf('\nAll FLDA likelihood-q results saved to %s\n', save_file);

summary_table = make_flda_summary_table(results, DESIGNS);
writetable(summary_table, fullfile(OUTPUT_DIR, 'terminal_flda_likelihood_summary.csv'));
plot_flda_results(results, DESIGNS, fig_dir);

fprintf('\n\n===== Summary FLDA likelihood-q (mean +/- std over %d reps) =====\n', nRep);
for d_idx = 1:nDesigns
    fprintf('\n====== Design: %s ======\n', DESIGNS{d_idx});
    for MODEL_pos = 1:nModels
        res = results{d_idx, MODEL_pos};
        fprintf('\n  Model %d:\n', res.MODEL);
        for mi = 1:numel(res.M_set)
            fprintf('    M = %3d: FLDA=%.4f+-%.4f | q %.2f | time %.2fs\n', ...
                res.M_set(mi), ...
                mean(res.risk_flda_mat(mi,:), 'omitnan'), std(res.risk_flda_mat(mi,:), 'omitnan'), ...
                mean(res.J_flda_mat(mi,:), 'omitnan'), ...
                mean(res.time_flda_mat(mi,:), 'omitnan'));
        end
    end
end

total_elapsed = toc(overall_start);
fprintf('\n===== Script completed. Total runtime: %.1f min (%.2f hr) =====\n', ...
    total_elapsed / 60, total_elapsed / 3600);

function model_defs = make_model_defs()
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
end

function basis_fun = normalized_basis(raw_fun)
norm_grid = linspace(0, 10, 2001);
raw_vals = raw_fun(norm_grid);
norm_val = sqrt(trapz(norm_grid, raw_vals .^ 2));
if norm_val <= eps
    error('Cannot normalize a zero basis function.');
end
basis_fun = @(t) raw_fun(t) ./ norm_val;
end

function basis_funs = fourier_tail_basis(n_tail, start_freq)
basis_funs = cell(1, n_tail);
freq = start_freq;
for jj = 1:n_tail
    if mod(jj, 2) == 1
        f = freq;
        basis_funs{jj} = @(t) sqrt(2/10) * cos(f*pi*t/10);
    else
        f = freq;
        basis_funs{jj} = @(t) sqrt(2/10) * sin(f*pi*t/10);
        freq = freq + 1;
    end
end
end

function flag = design_to_flag(OBS_DESIGN)
if strcmpi(OBS_DESIGN, 'yao')
    flag = 1;
elseif strcmpi(OBS_DESIGN, 'regular_sparse')
    flag = 2;
elseif strcmpi(OBS_DESIGN, 'regular_dense')
    flag = 3;
elseif strcmpi(OBS_DESIGN, 'fixed_yao')
    flag = 4;
elseif strcmpi(OBS_DESIGN, 'random_sparse')
    flag = 5;
elseif strcmpi(OBS_DESIGN, 'uniform')
    flag = 6;
else
    flag = 7;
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

function q_best = selectQ_flda_cv(y_cell, t_cell, labels, q_candidates, grid_vec_bc, norder, h_fixed, p_fixed)
q_candidates = q_candidates(:)';
q_candidates = q_candidates(isfinite(q_candidates));
q_candidates = q_candidates((q_candidates - norder + 2) >= 3);
if isempty(q_candidates)
    q_best = norder + 1;
    return;
end
nFold = min([5, sum(labels == 1), sum(labels == 2)]);
if nFold < 2
    q_best = q_candidates(1);
    return;
end
cp = cvpartition(labels, 'KFold', nFold);
scores = -inf(numel(q_candidates), 1);
for jj = 1:numel(q_candidates)
    qc = q_candidates(jj);
    nbreaks = qc - norder + 2;
    fold_score = -inf(nFold, 1);
    for ff = 1:nFold
        tr = training(cp, ff);
        te = test(cp, ff);
        train_idx = find(tr);
        test_idx = find(te);
        flda_in_tr = build_flda_input(y_cell, t_cell, labels, train_idx, grid_vec_bc);
        flda_in_te = build_flda_input(y_cell, t_cell, labels, test_idx, grid_vec_bc);
        [flda_par, ~, ~, flda_FullS, ~] = ...
            fldafit(flda_in_tr, norder, nbreaks, h_fixed, p_fixed, ...
            0.0, numel(grid_vec_bc), grid_vec_bc, 1e-6);
        like_te = calcobslike_safe(flda_par, flda_in_te, flda_FullS(flda_in_te.timeindex, :));
        fold_score(ff) = like_te / max(1, numel(unique(flda_in_te.curve)));
    end
    finite_score = fold_score(isfinite(fold_score));
    if ~isempty(finite_score)
        scores(jj) = mean(finite_score);
    end
end
[~, idx] = max(scores);
q_best = q_candidates(idx);
if isempty(q_best) || ~isfinite(q_best)
    q_best = q_candidates(1);
end
end

function like = calcobslike_safe(parameters, data, S)
class = data.class;
curve = data.curve;
y = data.y;
lambdazero = parameters.lambdazero(:);
Lambda = parameters.Lambda;
alpha = parameters.alpha;
Theta = parameters.Theta;
sigma = parameters.sigma;
D = parameters.D;
seq = 1:length(curve);
index = unique(curve);
vals = zeros(1, numel(index));
for ii = 1:numel(index)
    flag = curve == index(ii);
    x = seq(flag);
    Sij = S(x, :);
    yij = y(x);
    class_i = class(curve(x(1)));
    b = Lambda * alpha(class_i, :)';
    centy = yij - Sij * lambdazero - Sij * b;
    C = sigma * eye(length(x)) + Sij * Theta * diag(D) * Theta' * Sij';
    vals(ii) = centy' * (C \ centy) + sum(log(max(real(eig(C)), eps)));
end
like = -sum(vals) / 2;
end

function flda_in = build_flda_input(y_cell, t_cell, labels, idx_list, grid_vec_bc)
fd_y = [];
fd_curve = [];
fd_time = [];
cls = labels(idx_list);
for kk = 1:numel(idx_list)
    ii = idx_list(kk);
    obs_k = y_cell{ii}(:);
    tobs_k = t_cell{ii}(:);
    n_obs_k = numel(obs_k);
    fd_y = [fd_y; obs_k]; %#ok<AGROW>
    fd_curve = [fd_curve; kk * ones(n_obs_k, 1)]; %#ok<AGROW>
    fd_time = [fd_time; round((tobs_k / 10) * (numel(grid_vec_bc)-1)) + 1]; %#ok<AGROW>
end
flda_in = struct('y', fd_y, 'curve', fd_curve, 'timeindex', fd_time, 'class', cls(:));
end

function [latent_eig, grid_eig] = flda_cov_eigs(parameters, FullS)
latent_eig = NaN;
grid_eig = NaN;
if isfield(parameters, 'D')
    latent_eig = sort(real(parameters.D(:)), 'descend');
end
if isfield(parameters, 'Theta') && isfield(parameters, 'D')
    Theta = parameters.Theta;
    D = parameters.D(:);
    sigma = 0;
    if isfield(parameters, 'sigma') && ~isempty(parameters.sigma)
        sigma = parameters.sigma;
    end
    C = FullS * Theta * diag(D) * Theta' * FullS' + sigma * eye(size(FullS, 1));
    grid_eig = sort(real(eig((C + C') / 2)), 'descend');
end
end

function summary_table = make_flda_summary_table(results, DESIGNS)
rows = {};
for d_idx = 1:numel(DESIGNS)
    for model_pos = 1:size(results, 2)
        res = results{d_idx, model_pos};
        for mi = 1:numel(res.M_set)
            rows(end+1, :) = { ...
                DESIGNS{d_idx}, res.MODEL, res.M_set(mi), ...
                mean(res.risk_flda_mat(mi,:), 'omitnan'), ...
                std(res.risk_flda_mat(mi,:), 'omitnan'), ...
                mean(res.J_flda_mat(mi,:), 'omitnan'), ...
                mean(res.time_flda_mat(mi,:), 'omitnan')}; %#ok<AGROW>
        end
    end
end
summary_table = cell2table(rows, 'VariableNames', ...
    {'Design', 'Model', 'M', 'Risk_mean', 'Risk_sd', 'Q_mean', 'Time_mean'});
end

function plot_flda_results(results, DESIGNS, fig_dir)
nModels = size(results, 2);
nPlotCols = min(4, nModels);
nPlotRows = ceil(nModels / nPlotCols);
for d_idx = 1:numel(DESIGNS)
    fig = figure('Visible', 'off', 'Position', [50 50 1700 950], 'Name', DESIGNS{d_idx});
    for MODEL_pos = 1:nModels
        ax = subplot(nPlotRows, nPlotCols, MODEL_pos);
        hold(ax, 'on');
        res = results{d_idx, MODEL_pos};
        M_set = res.M_set;
        xCenters = 1:numel(M_set);
        for mi = 1:numel(M_set)
            bp = boxplot(ax, res.risk_flda_mat(mi, :)', ...
                'Positions', xCenters(mi), 'Widths', 0.25, 'Colors', [0, 0, 0]);
            set(findobj(bp, 'type', 'line'), 'LineWidth', 1.3);
            text(ax, xCenters(mi), 0.965, sprintf('q=%.0f', median(res.J_flda_mat(mi, :), 'omitnan')), ...
                'Color', [0, 0, 0], 'FontSize', 7, 'HorizontalAlignment', 'center');
        end
        set(ax, 'XTick', xCenters);
        set(ax, 'XTickLabel', arrayfun(@num2str, M_set, 'UniformOutput', false));
        xlabel(ax, 'M');
        ylabel(ax, 'Misclassification rate');
        title(ax, sprintf('%s | Model %d | FLDA likelihood-q', DESIGNS{d_idx}, res.MODEL), 'FontSize', 9);
        ylim(ax, [0 1]);
        grid(ax, 'on');
        box(ax, 'on');
        hold(ax, 'off');
    end
    saveas(fig, fullfile(fig_dir, sprintf('terminal_flda_likelihood_%s.png', DESIGNS{d_idx})));
    close(fig);
end
end

function progressUpdateFlda(msg)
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
fprintf('      [%s] rep %3d/%d done (M=%d, Model=%d) | FLDA=%.4f | q=%d\n', ...
    datestr(now, 'HH:MM:SS'), msg.rep, msg.nRep, msg.M, msg.MODEL, msg.r_flda, msg.J_flda);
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
