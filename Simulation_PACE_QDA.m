%% Terminal simulation: pooled PACE scores followed by empirical full QDA.

clear; clc; close all;
setenv('LANG', 'en_US.UTF-8');

SCRIPT_DIR = fileparts(mfilename('fullpath'));
if isempty(SCRIPT_DIR), SCRIPT_DIR = pwd; end
addpath(SCRIPT_DIR, '-begin');

PACE_PATH = strtrim(getenv('PACE_PATH'));
if isempty(PACE_PATH), PACE_PATH = fullfile(SCRIPT_DIR, 'PACE_matlab-master'); end
if ~isfolder(PACE_PATH), error('PACE_PATH does not exist: %s', PACE_PATH); end
addpath(genpath(PACE_PATH), '-begin');

SCORE_SOURCE = 'pooled_pace_conditional_scores_empirical_full_qda';
METHOD_LABEL = 'Direct PACE-QDA';
RESULT_FILE_TAG = 'terminal_direct_pace_qda';

RUN_LABEL = getenv('RUN_LABEL');
if isempty(RUN_LABEL)
    RUN_LABEL = 'PACE_QDA_shared_samples';
end
OUTPUT_DIR_NAME = getenv('OUTPUT_DIR_NAME');
if isempty(OUTPUT_DIR_NAME), OUTPUT_DIR_NAME = 'PACE_QDA_results'; end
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
% The original direct PACE-QDA run used no seed offset.
RANDOM_SEED_OFFSET = 0;
grid_vec = linspace(0, 10, 50);
M_set_sparse = [5, 7];
M_set_dense = 40;
DESIGNS = {'regular_sparse', 'random_sparse', 'uniform'};
DESIGN_SEED_IDS = [3, 4, 5];
ACTIVE_DESIGNS_ENV = strtrim(getenv('ACTIVE_DESIGNS'));
if ~isempty(ACTIVE_DESIGNS_ENV)
    requested_designs = strtrim(strsplit(ACTIVE_DESIGNS_ENV, ','));
    design_tokens = cellfun(@lower, DESIGNS, 'UniformOutput', false);
    requested_tokens = cellfun(@lower, requested_designs, 'UniformOutput', false);
    keep_design = ismember(design_tokens, requested_tokens);
    if any(keep_design)
        DESIGNS = DESIGNS(keep_design);
        DESIGN_SEED_IDS = DESIGN_SEED_IDS(keep_design);
    end
end
nDesigns = numel(DESIGNS);

DIM_SELECTION_MODE = lower(strtrim(getenv('DIM_SELECTION_MODE')));
if isempty(DIM_SELECTION_MODE), DIM_SELECTION_MODE = 'cv'; end

% Preserve the metadata fields used by existing result files.
DIRECT_PACE_QDA = true;
POOLED_ORDERED_PROPOSED = false;
POOLED_ORDERED_ETA_CANDIDATES = [0, 0.2, 0.4, 0.6, 0.8, 1];
CLASSWISE_DIM_METHOD = 'fullj';
CLASSWISE_FVE_THRESHOLD = NaN;
COMPONENT_RANKING_MODE = 'legacy';
COV_CORRECTION_WEIGHTS = 1;
QDA_COVARIANCE_MODE = 'empirical_corrected';

PACE_RHO_CANDIDATES_ENV = strtrim(getenv('PACE_RHO_CANDIDATES'));
% Backward-compatible fallback for older launch scripts.
if isempty(PACE_RHO_CANDIDATES_ENV)
    PACE_RHO_CANDIDATES_ENV = strtrim(getenv('PACE_ETA_CANDIDATES'));
end
if isempty(PACE_RHO_CANDIDATES_ENV)
    PACE_RHO_CANDIDATES = [0, 0.2, 0.4, 0.6, 0.8, 1];
else
    PACE_RHO_CANDIDATES = sscanf(strrep(PACE_RHO_CANDIDATES_ENV, ',', ' '), '%f').';
    PACE_RHO_CANDIDATES = PACE_RHO_CANDIDATES(isfinite(PACE_RHO_CANDIDATES) & PACE_RHO_CANDIDATES >= 0);
    if isempty(PACE_RHO_CANDIDATES), PACE_RHO_CANDIDATES = [0, 0.2, 0.4, 0.6, 0.8, 1]; end
end
CV_LOSS_MODE = lower(strtrim(getenv('CV_LOSS_MODE')));
if isempty(CV_LOSS_MODE), CV_LOSS_MODE = 'misclass'; end
if ~ismember(CV_LOSS_MODE, {'misclass', 'logloss'})
    error('Unknown CV_LOSS_MODE: %s', CV_LOSS_MODE);
end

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
            'risk_proposed_mat', zeros(nM_pre, nRep), ...
            'risk_direct_pace_qda_mat', nan(nM_pre, nRep), ...
            'risk_pooled_ordered_proposed_mat', nan(nM_pre, nRep), ...
            'J_proposed_mat', zeros(nM_pre, nRep), ...
            'J_direct_pace_qda_mat', nan(nM_pre, nRep), ...
            'J_direct_pace_qda_cv_loss_mat', nan(nM_pre, nRep), ...
            'D_pooled_ordered_proposed_mat', nan(nM_pre, nRep), ...
            'D_pooled_ordered_proposed_cv_loss_mat', nan(nM_pre, nRep), ...
            'eta_pooled_ordered_proposed_mat', nan(nM_pre, nRep), ...
            'J_pooled_pace_mat', nan(nM_pre, nRep), ...
            'J_class1_mat', zeros(nM_pre, nRep), ...
            'J_class2_mat', zeros(nM_pre, nRep), ...
            'common_basis_dim_mat', zeros(nM_pre, nRep), ...
            'rho_proposed_mat', nan(nM_pre, nRep), ...
            'cov_correction_weight_mat', nan(nM_pre, nRep), ...
            'proposed_order', {cell(nM_pre, nRep)}, ...
            'proposed_weights', {cell(nM_pre, nRep)}, ...
            'proposed_qda_mu', {cell(nM_pre, nRep)}, ...
            'proposed_qda_sigma', {cell(nM_pre, nRep)}, ...
            'direct_pace_qda_mu', {cell(nM_pre, nRep)}, ...
            'direct_pace_qda_sigma', {cell(nM_pre, nRep)}, ...
            'pooled_ordered_proposed_order', {cell(nM_pre, nRep)}, ...
            'pooled_ordered_proposed_weights', {cell(nM_pre, nRep)}, ...
            'pooled_ordered_proposed_qda_mu', {cell(nM_pre, nRep)}, ...
            'pooled_ordered_proposed_qda_sigma', {cell(nM_pre, nRep)}, ...
            'proposed_predict_mu', {cell(nM_pre, nRep)}, ...
            'proposed_predict_cov', {cell(nM_pre, nRep)}, ...
            'pace_fpca_cov_eig', {cell(nM_pre, nRep)}, ...
            'true_cov_eig_class1', sort(real(eig(md_pre.Sigma_1)), 'descend'), ...
            'true_cov_eig_class2', sort(real(eig(md_pre.Sigma_2)), 'descend'), ...
            'time_proposed_mat', zeros(nM_pre, nRep), ...
            'time_direct_pace_qda_mat', nan(nM_pre, nRep), ...
            'SCORE_SOURCE', SCORE_SOURCE, ...
            'METHOD_LABEL', METHOD_LABEL, ...
            'DIRECT_PACE_QDA', DIRECT_PACE_QDA, ...
            'POOLED_ORDERED_PROPOSED', POOLED_ORDERED_PROPOSED, ...
            'POOLED_ORDERED_ETA_CANDIDATES', POOLED_ORDERED_ETA_CANDIDATES, ...
            'DIM_SELECTION_MODE', DIM_SELECTION_MODE, ...
            'CLASSWISE_DIM_METHOD', CLASSWISE_DIM_METHOD, ...
            'CLASSWISE_FVE_THRESHOLD', CLASSWISE_FVE_THRESHOLD, ...
            'COMPONENT_RANKING_MODE', COMPONENT_RANKING_MODE, ...
            'COV_CORRECTION_WEIGHTS', COV_CORRECTION_WEIGHTS, ...
            'QDA_COVARIANCE_MODE', QDA_COVARIANCE_MODE, ...
            'CV_LOSS_MODE', CV_LOSS_MODE, ...
            'RUN_LABEL', RUN_LABEL);
    end
end

overall_start = tic;
all_M_sorted = unique([M_set_sparse, M_set_dense]);
M_VALUES_TO_RUN_ENV = strtrim(getenv('M_VALUES_TO_RUN'));
if ~isempty(M_VALUES_TO_RUN_ENV)
    requested_M = sscanf( ...
        strrep(strrep(M_VALUES_TO_RUN_ENV, ',', ' '), ';', ' '), '%f').';
    requested_M = unique(requested_M(isfinite(requested_M)), 'stable');
    all_M_to_run = all_M_sorted(ismember(all_M_sorted, requested_M));
    if isempty(all_M_to_run)
        error('M_VALUES_TO_RUN did not match the canonical M sets.');
    end
else
    all_M_to_run = all_M_sorted;
end

for M_val = all_M_to_run
    fprintf('\n\n============================================================\n');
    fprintf('  %s M = %d | score source = %s', METHOD_LABEL, M_val, SCORE_SOURCE);
    fprintf('\n');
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
        % The historical sparse series was M = [4, 5, 7].
        original_sparse_M = [4, 5, 7];
        seed_m_idx = find(original_sparse_M == M_val, 1);
        M_prev = original_sparse_M(seed_m_idx - 1);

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
            fprintf('    M = %d (design=%s, Model=%d) [parfor %d reps ...]\n', M, OBS_DESIGN, MODEL, nRep);
            m_start = tic;

            c_grid_bc = linspace(0, 10, num_grid_points);
            c50_bc = linspace(0, 10, 50);
            grid_vec_bc = grid_vec;
            design_flag = design_to_flag(OBS_DESIGN);
            design_seed_id_bc = DESIGN_SEED_IDS(d_idx);
            dim_selection_mode_bc = DIM_SELECTION_MODE;

            tmp_Jmax = zeros(1, nRep);
            tmp_proposed = zeros(1, nRep);
            tmp_J_proposed = zeros(1, nRep);
            tmp_direct_cv_loss = nan(1, nRep);
            tmp_J_class1 = nan(1, nRep);
            tmp_J_class2 = nan(1, nRep);
            tmp_common_basis_dim = nan(1, nRep);
            tmp_rho_proposed = nan(1, nRep);
            tmp_cov_correction_weight = nan(1, nRep);
            tmp_proposed_order = cell(1, nRep);
            tmp_proposed_weights = cell(1, nRep);
            tmp_proposed_qda_mu = cell(1, nRep);
            tmp_proposed_qda_sigma = cell(1, nRep);
            tmp_proposed_predict_mu = cell(1, nRep);
            tmp_proposed_predict_cov = cell(1, nRep);
            tmp_pace_fpca_cov_eig = cell(1, nRep);
            tmp_time_proposed = zeros(1, nRep);

            dq = parallel.pool.DataQueue;
            progressUpdateProposed(struct('action', 'reset', 'nRep', nRep, 'M', M, ...
                'MODEL', MODEL, 'method_label', METHOD_LABEL));
            afterEach(dq, @progressUpdateProposed);

            parfor rep = 1:nRep
                warning('off', 'all');
                if use_shared_samples
                    [y_cell, t_cell, true_label, ...
                        y_cell_test, t_cell_test, test_label] = ...
                        simulation_samples(MODEL, OBS_DESIGN, M, rep, 'generate');
                else
                    seed_value = rep * 10000 + MODEL * 100 + seed_m_idx * 10 + ...
                        design_seed_id_bc * 1000 + RANDOM_SEED_OFFSET;
                    rng(mod(seed_value, 2^32));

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

                t_proposed = tic;
                % Pooled PACE followed by full QDA on the natural PACE-score order.
                % Class parameters are the empirical score mean and MLE covariance;
                % no posterior-score covariance correction is added.
                p_opt = setOptions('selection_k', J_true, 'maxk', J_true, ...
                    'regular', 0, 'verbose', 'off');
                yy = FPCA(y_cell, t_cell, p_opt);
                xi_est = getVal(yy, 'xi_est');
                mu_func = getVal(yy, 'mu');
                phi_mat = getVal(yy, 'phi');
                lambda_pace = getVal(yy, 'lambda');
                sigma_pace = getVal(yy, 'sigma');
                sigmanew_pace = getVal(yy, 'sigmanew');
                out1_pace = getVal(yy, 'out1');
                regular_pace = getVal(yy, 'regular');
                rho_pace = getVal(yy, 'rho_opt');
                mu_vec = mu_func(:);
                xi_test_centered = estimate_pace_scores_for_new_curves( ...
                    y_cell_test, t_cell_test, mu_vec, phi_mat, lambda_pace, ...
                    sigma_pace, sigmanew_pace, out1_pace, regular_pace, ...
                    rho_pace, grid_vec_bc);

                Jmax_rep = min(J_true, size(xi_est, 2));
                max_qda_dim = qda_dimension_cap(true_label);
                J_candidates = 1:min(Jmax_rep, max_qda_dim);
                if strcmpi(dim_selection_mode_bc, 'true')
                    D_proposed = J_candidates(end);
                    direct_cv_loss = NaN;
                else
                    [D_proposed, direct_cv_loss] = selectJ_empirical_full_qda_cv( ...
                        xi_est, true_label, J_candidates);
                end
                selected_proposed = 1:D_proposed;
                qda_proposed = fit_empirical_full_qda_scores( ...
                    xi_est(:, selected_proposed), true_label);
                proposed_params = empirical_full_qda_params(qda_proposed);
                pred_proposed = predict_empirical_full_qda_scores( ...
                    qda_proposed, xi_test_centered(:, selected_proposed));
                r_proposed = mean(pred_proposed ~= test_label);

                rho_proposed = NaN;
                cov_correction_weight = NaN;
                proposed_order = (1:Jmax_rep).';
                proposed_weights = ones(Jmax_rep, 1);
                score_meta_K1 = NaN;
                score_meta_K2 = NaN;
                score_meta_common_dim = size(xi_est, 2);
                score_meta_fpca_eig = sort(real(lambda_pace(:)), 'descend');
                elapsed_proposed = toc(t_proposed);

                tmp_proposed(rep) = r_proposed;
                tmp_Jmax(rep) = Jmax_rep;
                tmp_J_proposed(rep) = D_proposed;
                tmp_direct_cv_loss(rep) = direct_cv_loss;
                tmp_J_class1(rep) = score_meta_K1;
                tmp_J_class2(rep) = score_meta_K2;
                tmp_common_basis_dim(rep) = score_meta_common_dim;
                tmp_rho_proposed(rep) = rho_proposed;
                tmp_cov_correction_weight(rep) = cov_correction_weight;
                tmp_proposed_order{rep} = proposed_order(:);
                tmp_proposed_weights{rep} = proposed_weights(:);
                tmp_proposed_qda_mu{rep} = proposed_params.mu;
                tmp_proposed_qda_sigma{rep} = proposed_params.sigma;
                tmp_proposed_predict_mu{rep} = proposed_params.mu;
                tmp_proposed_predict_cov{rep} = proposed_params.sigma;
                tmp_pace_fpca_cov_eig{rep} = score_meta_fpca_eig;
                tmp_time_proposed(rep) = elapsed_proposed;

                send(dq, struct('action', 'rep_done', 'rep', rep, 'nRep', nRep, ...
                    'M', M, 'MODEL', MODEL, 'r_proposed', r_proposed));
            end

            res = results{d_idx, MODEL_pos};
            res.uses_shared_samples(m_idx) = use_shared_samples;
            res.Jmax_mat(m_idx, :) = tmp_Jmax;
            res.risk_proposed_mat(m_idx, :) = tmp_proposed;
            res.J_proposed_mat(m_idx, :) = tmp_J_proposed;
            res.J_class1_mat(m_idx, :) = tmp_J_class1;
            res.J_class2_mat(m_idx, :) = tmp_J_class2;
            res.common_basis_dim_mat(m_idx, :) = tmp_common_basis_dim;
            res.rho_proposed_mat(m_idx, :) = tmp_rho_proposed;
            res.cov_correction_weight_mat(m_idx, :) = tmp_cov_correction_weight;
            res.proposed_order(m_idx, :) = tmp_proposed_order;
            res.proposed_weights(m_idx, :) = tmp_proposed_weights;
            res.proposed_qda_mu(m_idx, :) = tmp_proposed_qda_mu;
            res.proposed_qda_sigma(m_idx, :) = tmp_proposed_qda_sigma;
            res.proposed_predict_mu(m_idx, :) = tmp_proposed_predict_mu;
            res.proposed_predict_cov(m_idx, :) = tmp_proposed_predict_cov;
            res.pace_fpca_cov_eig(m_idx, :) = tmp_pace_fpca_cov_eig;
            res.time_proposed_mat(m_idx, :) = tmp_time_proposed;
            res.risk_direct_pace_qda_mat(m_idx, :) = tmp_proposed;
            res.J_direct_pace_qda_mat(m_idx, :) = tmp_J_proposed;
            res.J_direct_pace_qda_cv_loss_mat(m_idx, :) = tmp_direct_cv_loss;
            res.J_pooled_pace_mat(m_idx, :) = tmp_Jmax;
            res.direct_pace_qda_mu(m_idx, :) = tmp_proposed_qda_mu;
            res.direct_pace_qda_sigma(m_idx, :) = tmp_proposed_qda_sigma;
            res.time_direct_pace_qda_mat(m_idx, :) = tmp_time_proposed;
            results{d_idx, MODEL_pos} = res;

            fprintf('    done in %.1fs | %s=%.4f\n', ...
                toc(m_start), METHOD_LABEL, mean(tmp_proposed));
        end
    end

    ckpt_file = fullfile(OUTPUT_DIR, sprintf('%s_checkpoint_M%d_new.mat', RESULT_FILE_TAG, M_val));
    save(ckpt_file, 'results', 'DESIGNS', 'M_set_sparse', 'M_set_dense', ...
        'nRep', 'model_defs', 'PACE_RHO_CANDIDATES', ...
        'POOLED_ORDERED_ETA_CANDIDATES', ...
        'RUN_LABEL', 'DIM_SELECTION_MODE', 'CLASSWISE_DIM_METHOD', ...
        'CLASSWISE_FVE_THRESHOLD', ...
        'COMPONENT_RANKING_MODE', 'COV_CORRECTION_WEIGHTS', ...
        'QDA_COVARIANCE_MODE', ...
        'CV_LOSS_MODE', 'SCORE_SOURCE', 'METHOD_LABEL', 'DIRECT_PACE_QDA', ...
        'POOLED_ORDERED_PROPOSED', ...
        'RESULT_FILE_TAG', 'ACTIVE_MODELS', 'nModels', ...
        'DESIGN_SEED_IDS', 'RANDOM_SEED_OFFSET', 'all_M_to_run');
    fprintf('\n  >> Checkpoint saved: %s\n', ckpt_file);
end

save_file = fullfile(OUTPUT_DIR, sprintf('%s_results_all_new.mat', RESULT_FILE_TAG));
save(save_file, 'results', 'DESIGNS', 'M_set_sparse', 'M_set_dense', ...
    'nRep', 'model_defs', 'PACE_RHO_CANDIDATES', ...
    'POOLED_ORDERED_ETA_CANDIDATES', ...
    'RUN_LABEL', 'DIM_SELECTION_MODE', 'CLASSWISE_DIM_METHOD', ...
    'CLASSWISE_FVE_THRESHOLD', ...
    'COMPONENT_RANKING_MODE', 'COV_CORRECTION_WEIGHTS', ...
    'QDA_COVARIANCE_MODE', ...
    'CV_LOSS_MODE', 'SCORE_SOURCE', 'METHOD_LABEL', 'DIRECT_PACE_QDA', ...
    'POOLED_ORDERED_PROPOSED', ...
    'RESULT_FILE_TAG', 'ACTIVE_MODELS', 'nModels', ...
    'DESIGN_SEED_IDS', 'RANDOM_SEED_OFFSET', 'all_M_to_run');
fprintf('\nAll %s results saved to %s\n', METHOD_LABEL, save_file);

plot_proposed_results(results, DESIGNS, fig_dir);

fprintf('\n\n===== Summary %s (%s, mean +/- std over %d reps) =====\n', ...
    RESULT_FILE_TAG, SCORE_SOURCE, nRep);
for d_idx = 1:nDesigns
    fprintf('\n====== Design: %s ======\n', DESIGNS{d_idx});
    for MODEL_pos = 1:nModels
        res = results{d_idx, MODEL_pos};
        fprintf('\n  Model %d:\n', res.MODEL);
        for mi = 1:numel(res.M_set)
            fprintf('    M = %3d: Direct PACE-QDA=%.4f+-%.4f | J %.2f\n', ...
                res.M_set(mi), ...
                mean(res.risk_direct_pace_qda_mat(mi,:), 'omitnan'), ...
                std(res.risk_direct_pace_qda_mat(mi,:), 'omitnan'), ...
                mean(res.J_direct_pace_qda_mat(mi,:), 'omitnan'));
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

function basis = fourier_tail_basis(n_tail, start_freq)
basis = cell(1, n_tail);
freq = start_freq;
for jj = 1:n_tail
    f = freq;
    if mod(jj, 2) == 1
        basis{jj} = @(t) sqrt(2/10) * cos(f*pi*t/10);
    else
        basis{jj} = @(t) sqrt(2/10) * sin(f*pi*t/10);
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
elseif strcmpi(OBS_DESIGN, 'random_sparse')
    flag = 4;
elseif strcmpi(OBS_DESIGN, 'uniform')
    flag = 5;
else
    error('Unknown observation design: %s', OBS_DESIGN);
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
        m_i = randi([2, M]);
        idx_s = randperm(num_grid_points, m_i);
        t_obs = sort(c_grid(idx_s));
    elseif design_flag == 5
        t_obs = sort(rand(1, M) * 10);
    else
        error('Unknown design flag: %d', design_flag);
    end
    X_true = zeros(size(t_obs));
    for jj = 1:J_true
        X_true = X_true + scores(ii, jj) * psi{jj}(t_obs);
    end
    y_cell{ii} = X_true + normrnd(0, sqrt(sigma2), size(t_obs));
    t_cell{ii} = t_obs;
end
end

function cap = qda_dimension_cap(labels)
classes = unique(labels(:));
counts = arrayfun(@(c) sum(labels(:) == c), classes);
if numel(counts) < 2 || any(counts < 2)
    cap = 1;
else
    cap = max(1, min(counts) - 1);
end
end

function [J_best, loss_best] = selectJ_empirical_full_qda_cv(X, labels, J_candidates)
% Select the natural PACE-score truncation using the same empirical full-QDA
% classifier used for the final fit.
J_candidates = J_candidates(:).';
if isempty(J_candidates)
    J_best = 1;
    loss_best = NaN;
    return;
end
n_folds = min([5, sum(labels == 1), sum(labels == 2)]);
if n_folds < 2
    J_best = J_candidates(1);
    loss_best = NaN;
    return;
end
cp = cvpartition(labels, 'KFold', n_folds);
losses = inf(size(J_candidates));
for jj = 1:numel(J_candidates)
    J = J_candidates(jj);
    fold_loss = inf(n_folds, 1);
    for ff = 1:n_folds
        tr = training(cp, ff);
        te = test(cp, ff);
        if numel(unique(labels(tr))) < 2
            continue;
        end
        mdl = fit_empirical_full_qda_scores(X(tr, 1:J), labels(tr));
        pred = predict_empirical_full_qda_scores(mdl, X(te, 1:J));
        fold_loss(ff) = mean(pred ~= labels(te));
    end
    finite_loss = fold_loss(isfinite(fold_loss));
    if ~isempty(finite_loss)
        losses(jj) = mean(finite_loss);
    end
end
[loss_best, best_idx] = min(losses);
J_best = J_candidates(best_idx);
end

function mdl = fit_empirical_full_qda_scores(X, labels)
% Full QDA with exactly the empirical class mean and MLE covariance:
%   mu_c = mean(X_c), Sigma_c = (X_c-mu_c)'(X_c-mu_c)/n_c.
classes = unique(labels(:));
mdl = struct();
mdl.classes = classes;
mdl.mu = cell(numel(classes), 1);
mdl.sigma = cell(numel(classes), 1);
mdl.prior = zeros(numel(classes), 1);
for cc = 1:numel(classes)
    Xi = X(labels(:) == classes(cc), :);
    mdl.mu{cc} = mean(Xi, 1);
    Xc = Xi - mdl.mu{cc};
    mdl.sigma{cc} = (Xc.' * Xc) / size(Xi, 1);
    mdl.sigma{cc} = (mdl.sigma{cc} + mdl.sigma{cc}.') / 2;
    mdl.prior(cc) = size(Xi, 1) / size(X, 1);
end
end

function params = empirical_full_qda_params(mdl)
params = struct();
params.classes = mdl.classes(:);
params.mu = mdl.mu;
params.sigma = mdl.sigma;
params.prior = mdl.prior(:);
end

function [pred, score] = predict_empirical_full_qda_scores(mdl, X)
% The stored Sigma is untouched. Eigenvalue flooring is used only in the
% numerical inverse/log-determinant if a sample covariance is singular.
n = size(X, 1);
C = numel(mdl.classes);
score = -inf(n, C);
for cc = 1:C
    S = (mdl.sigma{cc} + mdl.sigma{cc}.') / 2;
    [U, D] = eig(S);
    d = real(diag(D));
    scale = max([1; abs(d)]);
    tol = 1e-10 * scale;
    d_num = max(d, tol);
    centered = X - mdl.mu{cc};
    rotated = centered * U;
    quad = sum((rotated .^ 2) ./ d_num.', 2);
    logdet = sum(log(d_num));
    score(:, cc) = -0.5 * (quad + logdet) + log(max(mdl.prior(cc), realmin));
end
[~, idx] = max(score, [], 2);
pred = mdl.classes(idx);
end

function [xi_new, xi_var_new] = estimate_pace_scores_for_new_curves(y_cell, t_cell, mu_vec, phi_mat, lambda, sigma, sigmanew, out1, regular, rho, grid_vec)
noeig = size(phi_mat, 2);
xi_new = nan(numel(y_cell), noeig);
if isempty(lambda), lambda = ones(noeig, 1); end
lambda = lambda(:);
if numel(lambda) < noeig
    lambda = [lambda; repmat(lambda(end), noeig - numel(lambda), 1)];
end
lambda = lambda(1:noeig);
if isempty(sigma) || ~isfinite(sigma), sigma = 1e-6; end
if isempty(sigmanew) || ~isfinite(sigmanew), sigmanew = sigma; end
if isempty(rho) || (isnumeric(rho) && ~isfinite(rho)), rho = 1e-6; end
if isempty(regular) || ~isfinite(regular), regular = 0; end
if isempty(out1) || numel(out1) ~= numel(mu_vec)
    out1 = linspace(grid_vec(1), grid_vec(end), numel(mu_vec));
end
[xi_new, xi_var_new, ~] = getScores1(y_cell, t_cell, mu_vec(:).', phi_mat, lambda, ...
    sigma, sigmanew, noeig, 1, 'CE', 0, out1(:).', regular, rho);
if any(~isfinite(xi_new(:)))
    xi_fallback = interpolate_project_pace_scores(y_cell, t_cell, mu_vec, phi_mat, grid_vec);
    bad = any(~isfinite(xi_new), 2);
    xi_new(bad, :) = xi_fallback(bad, :);
    for ii = find(bad(:)).'
        xi_var_new{ii} = zeros(noeig, noeig);
    end
end
end

function xi_new = interpolate_project_pace_scores(y_cell, t_cell, mu_vec, phi_mat, grid_vec)
n = numel(y_cell);
noeig = size(phi_mat, 2);
xi_new = zeros(n, noeig);
Mgrid = numel(mu_vec);
t_fpca = linspace(grid_vec(1), grid_vec(end), Mgrid);
for ii = 1:n
    to = t_cell{ii}(:);
    yo = y_cell{ii}(:);
    [to, ord_s] = sort(to);
    yo = yo(ord_s);
    [to, iu] = unique(to, 'stable');
    yo = yo(iu);
    if numel(to) < 2
        xi_new(ii, :) = NaN;
        continue;
    end
    xg = interp1(to, yo, t_fpca(:), 'linear', 'extrap');
    xg_centered = xg(:) - mu_vec(:);
    xi_new(ii, :) = (xg_centered' * phi_mat) / Mgrid;
end
end

function progressUpdateProposed(msg)
persistent completed_count total_rep progress_tic current_M current_MODEL current_method_label
if isfield(msg, 'action') && strcmp(msg.action, 'reset')
    completed_count = 0;
    total_rep = msg.nRep;
    progress_tic = tic;
    current_M = msg.M;
    current_MODEL = msg.MODEL;
    current_method_label = msg.method_label;
    return;
end
if ~(isfield(msg, 'action') && strcmp(msg.action, 'rep_done')), return; end
completed_count = completed_count + 1;
fprintf('      [%s] rep %3d/%d done (M=%d, Model=%d) | %s=%.4f\n', ...
    datestr(now, 'HH:MM:SS'), msg.rep, msg.nRep, msg.M, msg.MODEL, ...
    current_method_label, msg.r_proposed);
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

function plot_proposed_results(results, DESIGNS, fig_dir)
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
            bp = boxplot(ax, res.risk_proposed_mat(mi, :)', ...
                'Positions', xCenters(mi), 'Widths', 0.25, 'Colors', [0, 0, 0]);
            set(findobj(bp, 'type', 'line'), 'LineWidth', 1.3);
            text(ax, xCenters(mi), 0.965, sprintf('d=%.0f', median(res.J_proposed_mat(mi, :), 'omitnan')), ...
                'Color', [0, 0, 0], 'FontSize', 7, 'HorizontalAlignment', 'center');
        end
        set(ax, 'XTick', xCenters);
        set(ax, 'XTickLabel', arrayfun(@num2str, M_set, 'UniformOutput', false));
        xlabel(ax, 'M');
        ylabel(ax, 'Misclassification rate');
        score_label = strrep(res.SCORE_SOURCE, '_', '\_');
        title(ax, sprintf('%s | Model %d | %s %s', ...
            DESIGNS{d_idx}, res.MODEL, res.METHOD_LABEL, score_label), 'FontSize', 9);
        ylim(ax, [0 1]);
        grid(ax, 'on');
        box(ax, 'on');
        hold(ax, 'off');
    end
    plot_tag = 'terminal_direct_pace_qda';
    saveas(fig, fullfile(fig_dir, sprintf('%s_%s_new.png', plot_tag, DESIGNS{d_idx})));
    close(fig);
end
end
