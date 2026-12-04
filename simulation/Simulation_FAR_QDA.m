function [summaryTable, riskResults] = Simulation_FAR_QDA( ...
    pacePath, outputDir, nRep)
%SIMULATION_FAR_QDA Evaluate FAR-QDA in the Table 1 simulation settings.
%
%   [SUMMARYTABLE, RISKRESULTS] = SIMULATION_FAR_QDA()
%   runs the three sparse designs, four models, M in {5,7}, and 100
%   repetitions used for the reported FAR-QDA results.
%
%   Optional inputs
%   ---------------
%   PACEPATH  Root directory of the PACE MATLAB package. If omitted, the
%             function checks the PACE_PATH environment variable and common
%             relative third-party directories.
%   OUTPUTDIR Directory for the MAT, CSV, and TeX outputs. The default is
%             FAR_QDA_results beside this file.
%   NREP      Number of repetitions. Use 100 for a full simulation. A
%             smaller value may be supplied only for a smoke test.
%             If a parallel pool already exists, it is used automatically;
%             otherwise, repetitions run serially.
%
%   Reproducibility settings
%   ------------------------
%   The reported FAR-QDA column uses RANDOM_SEED_OFFSET = 300000000.
%   For repetition r, original model m, canonical sparse-M index q, and
%   canonical design index d, the seed is
%
%       r*10000 + m*100 + q*10 + d*1000 + 300000000.
%
%   Prepare the shared Threefry samples with SIMULATION_SAMPLES(NREP) before
%   running this simulation.
%
%   The implementation fits one pooled PACE model, orders components by
%
%       W_j(eta) = (mu_1j-mu_2j)^2/s_2j
%                  + eta*(s_1j/s_2j-1)^2,
%
%   jointly selects D and eta by five-fold misclassification CV, and fits
%   posterior-variance-corrected diagonal QDA.
%
%   Dependencies
%   ------------
%   MATLAB Statistics and Machine Learning Toolbox and the complete PACE
%   MATLAB package are required, along with the shared sample cache.

scriptDir = fileparts(mfilename('fullpath'));
if isempty(scriptDir)
    scriptDir = pwd;
end
addpath(scriptDir, '-begin');
if nargin < 1 || isempty(pacePath)
    pacePath = locate_pace_package(scriptDir);
end
if nargin < 2 || isempty(outputDir)
    outputDir = fullfile(scriptDir, 'FAR_QDA_results');
end
if nargin < 3 || isempty(nRep)
    nRep = 100;
end
validateattributes(nRep, {'numeric'}, ...
    {'scalar', 'real', 'finite', 'integer', 'positive'});

if ~isfolder(pacePath)
    error('FARQDA:MissingPACE', 'PACE package directory was not found.');
end
addpath(genpath(pacePath), '-begin');
requiredFunctions = {'setOptions', 'FPCA', 'getVal', 'getScores1'};
for ii = 1:numel(requiredFunctions)
    if exist(requiredFunctions{ii}, 'file') ~= 2
        error('FARQDA:MissingPACEFunction', ...
            'Required PACE function is unavailable: %s.', ...
            requiredFunctions{ii});
    end
end
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

settings = struct();
settings.Method = 'FAR-QDA';
settings.DataSource = 'original_table1';
settings.SeedOffset = 300000000;
settings.NumRepetitions = nRep;
settings.NumTrainingPerClass = 50;
settings.NumTestPerClass = 250;
settings.NoiseVariance = 0.01;
settings.EtaCandidates = [0, 0.25, 0.5, 1, 2];
settings.NumCVFolds = 5;
settings.Designs = {'regular_sparse', 'random_sparse', 'uniform'};
settings.CanonicalDesignIds = [3, 4, 5];
settings.MValues = [5, 7];
settings.CanonicalMIndices = [2, 3];
settings.OriginalModelIds = [5, 8, 9, 12];
settings.DisplayedModelIds = 1:4;

grid = linspace(0, 10, 50);
modelDimensions = [12, 12, 15, 12];

nDesigns = numel(settings.Designs);
nModels = numel(settings.OriginalModelIds);
nM = numel(settings.MValues);
riskResults = cell(nDesigns, nModels, nM);
dimensionResults = cell(nDesigns, nModels, nM);
etaResults = cell(nDesigns, nModels, nM);
cvLossResults = cell(nDesigns, nModels, nM);

pool = gcp('nocreate');
if isempty(pool)
    workerLimit = 0;
else
    workerLimit = pool.NumWorkers;
end
warning('off', 'all');

for mPosition = 1:nM
    M = settings.MValues(mPosition);

    for designPosition = 1:nDesigns
        designName = settings.Designs{designPosition};

        for modelPosition = 1:nModels
            originalModelId = settings.OriginalModelIds(modelPosition);
            jmax = modelDimensions(modelPosition);
            etaCandidates = settings.EtaCandidates;
            riskByRepetition = zeros(1, nRep);
            dimensionByRepetition = zeros(1, nRep);
            etaByRepetition = zeros(1, nRep);
            cvLossByRepetition = zeros(1, nRep);

            parfor (repetition = 1:nRep, workerLimit)
                warning('off', 'all');
                [yTrain, tTrain, trainingLabels, yTest, tTest, testLabels] = ...
                    simulation_samples(originalModelId, designName, M, repetition);

                paceOptions = setOptions( ...
                    'selection_k', jmax, 'maxk', jmax, ...
                    'regular', 0, 'verbose', 'off');
                paceFit = FPCA(yTrain, tTrain, paceOptions);
                estimatedTrainingScores = getVal(paceFit, 'xi_est');
                meanFunction = getVal(paceFit, 'mu');
                eigenfunctions = getVal(paceFit, 'phi');
                eigenvalues = getVal(paceFit, 'lambda');
                measurementVariance = getVal(paceFit, 'sigma');
                predictionVariance = getVal(paceFit, 'sigmanew');
                paceGrid = getVal(paceFit, 'out1');
                regularFlag = getVal(paceFit, 'regular');
                paceRho = getVal(paceFit, 'rho_opt');

                [~, trainingPosteriorCovariances] = ...
                    estimate_pace_scores_for_new_curves( ...
                    yTrain, tTrain, meanFunction(:), eigenfunctions, ...
                    eigenvalues, measurementVariance, predictionVariance, ...
                    paceGrid, regularFlag, paceRho, grid);
                estimatedTestScores = estimate_pace_scores_for_new_curves( ...
                    yTest, tTest, meanFunction(:), eigenfunctions, ...
                    eigenvalues, measurementVariance, predictionVariance, ...
                    paceGrid, regularFlag, paceRho, grid);

                maxQdaDimension = qda_dimension_cap(trainingLabels);
                JAvailable = min([ ...
                    jmax, size(estimatedTrainingScores, 2), maxQdaDimension]);
                JAvailable = max(1, JAvailable);
                XTrain = estimatedTrainingScores(:, 1:JAvailable);
                XTest = estimatedTestScores(:, 1:JAvailable);
                posteriorCovariances = slice_score_covariances( ...
                    trainingPosteriorCovariances, [], 1:JAvailable);

                [selectedDimension, selectedEta, selectedCVLoss] = ...
                    select_dimension_and_eta( ...
                    XTrain, trainingLabels, 1:JAvailable, ...
                    etaCandidates, posteriorCovariances);
                componentOrder = pooled_ordered_component_order( ...
                    XTrain, trainingLabels, posteriorCovariances, selectedEta);
                selectedComponents = ...
                    componentOrder(1:selectedDimension);

                qdaModel = fit_corrected_diagonal_qda( ...
                    XTrain(:, selectedComponents), trainingLabels, ...
                    slice_score_covariances( ...
                    posteriorCovariances, [], selectedComponents));
                predictedLabels = predict_corrected_diagonal_qda( ...
                    qdaModel, XTest(:, selectedComponents));

                riskByRepetition(repetition) = mean( ...
                    predictedLabels ~= testLabels);
                dimensionByRepetition(repetition) = selectedDimension;
                etaByRepetition(repetition) = selectedEta;
                cvLossByRepetition(repetition) = selectedCVLoss;
            end

            riskResults{designPosition, modelPosition, mPosition} = ...
                riskByRepetition;
            dimensionResults{designPosition, modelPosition, mPosition} = ...
                dimensionByRepetition;
            etaResults{designPosition, modelPosition, mPosition} = ...
                etaByRepetition;
            cvLossResults{designPosition, modelPosition, mPosition} = ...
                cvLossByRepetition;

            fprintf(['%s | Model %d | M=%d | FAR-QDA %.4f (%.4f) | ' ...
                'D %.2f | eta %.2f\n'], ...
                designName, settings.DisplayedModelIds(modelPosition), M, ...
                mean(riskByRepetition), std(riskByRepetition), ...
                mean(dimensionByRepetition), mean(etaByRepetition));
        end
    end
end

summaryTable = build_summary_table( ...
    settings, riskResults, dimensionResults, etaResults);
writetable(summaryTable, ...
    fullfile(outputDir, 'far_qda_table_summary.csv'));
write_latex_rows(summaryTable, ...
    fullfile(outputDir, 'far_qda_table_rows.tex'));
save(fullfile(outputDir, 'far_qda_reproduction_results.mat'), ...
    'riskResults', 'dimensionResults', 'etaResults', ...
    'cvLossResults', 'summaryTable', 'settings');

if nRep == 100
    if all(summaryTable.MatchesReportedRounding)
        fprintf('\nAll 24 FAR-QDA entries match the reported table.\n');
    else
        warning('FARQDA:TableMismatch', ...
            ['At least one entry does not match the reported four-decimal ' ...
            'rounding. Check MATLAB, toolbox, and PACE versions.']);
    end
else
    fprintf('\nSmoke-test mode used NREP=%d. A full simulation uses NREP=100.\n', ...
        nRep);
end
fprintf('Outputs saved in: %s\n', outputDir);
end

function pacePath = locate_pace_package(scriptDir)
candidates = {};
environmentPath = strtrim(getenv('PACE_PATH'));
if ~isempty(environmentPath)
    candidates{end+1} = environmentPath;
end
candidates = [candidates, { ...
    fullfile(scriptDir, 'PACE_matlab-master'), ...
    fullfile(scriptDir, 'third_party', 'PACE_matlab-master'), ...
    fullfile(fileparts(scriptDir), 'PACE_matlab-master')}];

pacePath = '';
for ii = 1:numel(candidates)
    if isfolder(candidates{ii}) && ...
            ~isempty(dir(fullfile(candidates{ii}, '**', 'FPCA.m')))
        pacePath = candidates{ii};
        break;
    end
end
if isempty(pacePath)
    error('FARQDA:MissingPACE', ...
        ['PACE was not found. Supply PACEPATH or set the PACE_PATH ' ...
        'environment variable.']);
end
end

function [scores, posteriorCovariances] = ...
    estimate_pace_scores_for_new_curves( ...
    yCell, tCell, meanVector, eigenfunctions, eigenvalues, ...
    measurementVariance, predictionVariance, paceGrid, ...
    regularFlag, paceRho, fallbackGrid)
numberOfEigenfunctions = size(eigenfunctions, 2);
eigenvalues = eigenvalues(:);
if numel(eigenvalues) < numberOfEigenfunctions
    eigenvalues = [eigenvalues; repmat( ...
        eigenvalues(end), ...
        numberOfEigenfunctions - numel(eigenvalues), 1)];
end
eigenvalues = eigenvalues(1:numberOfEigenfunctions);
if isempty(measurementVariance) || ~isfinite(measurementVariance)
    measurementVariance = 1e-6;
end
if isempty(predictionVariance) || ~isfinite(predictionVariance)
    predictionVariance = measurementVariance;
end
if isempty(paceRho) || ...
        (isnumeric(paceRho) && ~isfinite(paceRho))
    paceRho = 1e-6;
end
if isempty(regularFlag) || ~isfinite(regularFlag)
    regularFlag = 0;
end
if isempty(paceGrid) || numel(paceGrid) ~= numel(meanVector)
    paceGrid = linspace( ...
        fallbackGrid(1), fallbackGrid(end), numel(meanVector));
end

[scores, posteriorCovariances, ~] = getScores1( ...
    yCell, tCell, meanVector(:).', eigenfunctions, eigenvalues, ...
    measurementVariance, predictionVariance, ...
    numberOfEigenfunctions, 1, 'CE', 0, paceGrid(:).', ...
    regularFlag, paceRho);

if any(~isfinite(scores(:)))
    fallbackScores = interpolate_project_scores( ...
        yCell, tCell, meanVector, eigenfunctions, fallbackGrid);
    invalidRows = any(~isfinite(scores), 2);
    scores(invalidRows, :) = fallbackScores(invalidRows, :);
    for subject = find(invalidRows(:)).'
        posteriorCovariances{subject} = zeros( ...
            numberOfEigenfunctions, numberOfEigenfunctions);
    end
end
end

function scores = interpolate_project_scores( ...
    yCell, tCell, meanVector, eigenfunctions, grid)
nSubjects = numel(yCell);
numberOfEigenfunctions = size(eigenfunctions, 2);
scores = zeros(nSubjects, numberOfEigenfunctions);
paceGrid = linspace(grid(1), grid(end), numel(meanVector));
for subject = 1:nSubjects
    observationTimes = tCell{subject}(:);
    observations = yCell{subject}(:);
    [observationTimes, order] = sort(observationTimes);
    observations = observations(order);
    [observationTimes, uniqueIndices] = ...
        unique(observationTimes, 'stable');
    observations = observations(uniqueIndices);
    if numel(observationTimes) < 2
        scores(subject, :) = NaN;
        continue;
    end
    interpolatedCurve = interp1( ...
        observationTimes, observations, paceGrid(:), ...
        'linear', 'extrap');
    centeredCurve = interpolatedCurve(:) - meanVector(:);
    scores(subject, :) = ...
        (centeredCurve.' * eigenfunctions) / numel(meanVector);
end
end

function [order, weights] = pooled_ordered_component_order( ...
    X, labels, posteriorCovariances, eta)
class1 = labels(:) == 1;
class2 = labels(:) == 2;
mean1 = mean(X(class1, :), 1);
mean2 = mean(X(class2, :), 1);
empiricalVariance1 = var(X(class1, :), 1, 1);
empiricalVariance2 = var(X(class2, :), 1, 1);
p = size(X, 2);
posteriorVariance1 = mean_score_covariance( ...
    slice_score_covariances( ...
    posteriorCovariances, class1, 1:p), p);
posteriorVariance2 = mean_score_covariance( ...
    slice_score_covariances( ...
    posteriorCovariances, class2, 1:p), p);
correctedVariance1 = empiricalVariance1 + diag(posteriorVariance1).';
correctedVariance2 = empiricalVariance2 + diag(posteriorVariance2).';

varianceFloor = max([1e-8, 1e-6 * max([ ...
    empiricalVariance1(:); empiricalVariance2(:); ...
    correctedVariance1(:); correctedVariance2(:)])]);
if ~isfinite(varianceFloor) || varianceFloor <= 0
    varianceFloor = 1e-8;
end
correctedVariance1 = max(correctedVariance1, varianceFloor);
correctedVariance2 = max(correctedVariance2, varianceFloor);

weights = ((mean1 - mean2) .^ 2) ./ correctedVariance2 + ...
    eta * ((correctedVariance1 ./ correctedVariance2) - 1) .^ 2;
weights(~isfinite(weights)) = -Inf;
[~, order] = sort(weights(:), 'descend');
end

function [bestDimension, bestEta, bestLoss] = ...
    select_dimension_and_eta( ...
    X, labels, dimensionCandidates, etaCandidates, ...
    posteriorCovariances)
numberOfFolds = min([5, sum(labels == 1), sum(labels == 2)]);
partition = cvpartition(labels, 'KFold', numberOfFolds);
losses = inf(numel(dimensionCandidates), numel(etaCandidates));

for dimensionPosition = 1:numel(dimensionCandidates)
    dimension = dimensionCandidates(dimensionPosition);
    for etaPosition = 1:numel(etaCandidates)
        foldLoss = inf(numberOfFolds, 1);
        for fold = 1:numberOfFolds
            trainingRows = training(partition, fold);
            validationRows = test(partition, fold);
            foldOrder = pooled_ordered_component_order( ...
                X(trainingRows, :), labels(trainingRows), ...
                slice_score_covariances( ...
                posteriorCovariances, trainingRows, 1:size(X, 2)), ...
                etaCandidates(etaPosition));
            selected = foldOrder(1:min(dimension, numel(foldOrder)));
            foldLoss(fold) = corrected_diagonal_qda_loss( ...
                X(trainingRows, selected), labels(trainingRows), ...
                X(validationRows, selected), labels(validationRows), ...
                slice_score_covariances( ...
                posteriorCovariances, trainingRows, selected));
        end
        finiteLoss = foldLoss(isfinite(foldLoss));
        if ~isempty(finiteLoss)
            losses(dimensionPosition, etaPosition) = mean(finiteLoss);
        end
    end
end

[bestLoss, flatIndex] = min(losses(:));
[dimensionPosition, etaPosition] = ...
    ind2sub(size(losses), flatIndex);
bestDimension = dimensionCandidates(dimensionPosition);
bestEta = etaCandidates(etaPosition);
end

function loss = corrected_diagonal_qda_loss( ...
    XTrain, trainLabels, XValidation, validationLabels, ...
    posteriorCovariances)
usableDimension = min( ...
    size(XTrain, 2), qda_dimension_cap(trainLabels));
if usableDimension < 1
    loss = Inf;
    return;
end
XTrain = XTrain(:, 1:usableDimension);
XValidation = XValidation(:, 1:usableDimension);
posteriorCovariances = slice_score_covariances( ...
    posteriorCovariances, [], 1:usableDimension);
model = fit_corrected_diagonal_qda( ...
    XTrain, trainLabels, posteriorCovariances);
prediction = predict_corrected_diagonal_qda(model, XValidation);
loss = mean(prediction(:) ~= validationLabels(:));
end

function model = fit_corrected_diagonal_qda( ...
    X, labels, posteriorCovariances)
classes = [1; 2];
p = size(X, 2);
pooledVariance = var(X, 1, 1);
varianceFloor = max(1e-8, 1e-6 * max(pooledVariance));
if isempty(varianceFloor) || ...
        ~isfinite(varianceFloor) || varianceFloor <= 0
    varianceFloor = 1e-8;
end

model = struct();
model.Classes = classes;
model.Means = cell(2, 1);
model.Variances = cell(2, 1);
model.Priors = zeros(2, 1);
for classPosition = 1:2
    rows = labels(:) == classes(classPosition);
    classScores = X(rows, :);
    model.Means{classPosition} = mean(classScores, 1);
    empiricalVariance = var(classScores, 1, 1);
    posteriorVariance = mean_score_covariance( ...
        slice_score_covariances( ...
        posteriorCovariances, rows, 1:p), p);
    correctedVariance = ...
        empiricalVariance + diag(posteriorVariance).';
    correctedVariance(~isfinite(correctedVariance) | ...
        correctedVariance <= 0) = varianceFloor;
    model.Variances{classPosition} = ...
        max(correctedVariance, varianceFloor);
    model.Priors(classPosition) = sum(rows) / numel(labels);
end
end

function prediction = predict_corrected_diagonal_qda(model, X)
numberOfSubjects = size(X, 1);
scoreMatrix = zeros(numberOfSubjects, numel(model.Classes));
for classPosition = 1:numel(model.Classes)
    centeredScores = X - model.Means{classPosition};
    variances = model.Variances{classPosition};
    scoreMatrix(:, classPosition) = -0.5 * ( ...
        sum((centeredScores .^ 2) ./ variances, 2) + ...
        sum(log(variances))) + ...
        log(max(model.Priors(classPosition), eps));
end
[~, classPosition] = max(scoreMatrix, [], 2);
prediction = model.Classes(classPosition);
end

function cap = qda_dimension_cap(labels)
classes = unique(labels(:));
classCounts = arrayfun(@(c) sum(labels(:) == c), classes);
if numel(classCounts) < 2 || any(classCounts < 2)
    cap = 1;
else
    cap = max(1, min(classCounts) - 1);
end
end

function subset = slice_score_covariances( ...
    posteriorCovariances, rows, columns)
if isempty(posteriorCovariances)
    subset = {};
    return;
end
if isempty(rows)
    rows = 1:numel(posteriorCovariances);
elseif islogical(rows)
    rows = find(rows(:));
else
    rows = rows(:).';
end
columns = columns(:).';
subset = cell(1, numel(rows));
for ii = 1:numel(rows)
    covariance = posteriorCovariances{rows(ii)};
    if isempty(covariance)
        subset{ii} = [];
    else
        subset{ii} = covariance(columns, columns);
    end
end
end

function averageCovariance = mean_score_covariance( ...
    posteriorCovariances, p)
averageCovariance = zeros(p, p);
numberValid = 0;
for ii = 1:numel(posteriorCovariances)
    covariance = posteriorCovariances{ii};
    if isempty(covariance)
        continue;
    end
    covariance = (covariance + covariance.') / 2;
    covariance(~isfinite(covariance)) = 0;
    averageCovariance = averageCovariance + covariance;
    numberValid = numberValid + 1;
end
if numberValid > 0
    averageCovariance = averageCovariance / numberValid;
end
averageCovariance = ...
    (averageCovariance + averageCovariance.') / 2;
end

function summary = build_summary_table( ...
    settings, riskResults, dimensionResults, etaResults)
reported = reported_far_qda_values();
numberOfRows = height(reported);
design = cell(numberOfRows, 1);
displayedModel = zeros(numberOfRows, 1);
originalModel = zeros(numberOfRows, 1);
M = zeros(numberOfRows, 1);
numberOfRepetitions = zeros(numberOfRows, 1);
meanRisk = zeros(numberOfRows, 1);
standardDeviation = zeros(numberOfRows, 1);
meanDimension = zeros(numberOfRows, 1);
meanEta = zeros(numberOfRows, 1);

row = 0;
for designPosition = 1:numel(settings.Designs)
    for modelPosition = 1:numel(settings.OriginalModelIds)
        for mPosition = 1:numel(settings.MValues)
            row = row + 1;
            risks = riskResults{ ...
                designPosition, modelPosition, mPosition};
            dimensions = dimensionResults{ ...
                designPosition, modelPosition, mPosition};
            eta = etaResults{ ...
                designPosition, modelPosition, mPosition};
            design{row} = settings.Designs{designPosition};
            displayedModel(row) = ...
                settings.DisplayedModelIds(modelPosition);
            originalModel(row) = ...
                settings.OriginalModelIds(modelPosition);
            M(row) = settings.MValues(mPosition);
            numberOfRepetitions(row) = numel(risks);
            meanRisk(row) = mean(risks);
            standardDeviation(row) = std(risks);
            meanDimension(row) = mean(dimensions);
            meanEta(row) = mean(eta);
        end
    end
end

matchesReportedRounding = ...
    round(meanRisk, 4) == reported.ReportedMean & ...
    round(standardDeviation, 4) == reported.ReportedSD;
summary = table( ...
    design, displayedModel, originalModel, M, numberOfRepetitions, ...
    meanRisk, standardDeviation, meanDimension, meanEta, ...
    reported.ReportedMean, reported.ReportedSD, ...
    matchesReportedRounding, ...
    'VariableNames', { ...
    'Design', 'Model', 'OriginalModel', 'M', 'N', ...
    'MeanRisk', 'SDRisk', 'MeanD', 'MeanEta', ...
    'ReportedMean', 'ReportedSD', 'MatchesReportedRounding'});
end

function reported = reported_far_qda_values()
design = [ ...
    repmat({'regular_sparse'}, 8, 1); ...
    repmat({'random_sparse'}, 8, 1); ...
    repmat({'uniform'}, 8, 1)];
model = repmat(repelem((1:4).', 2), 3, 1);
M = repmat(repmat([5; 7], 4, 1), 3, 1);
reportedMean = [ ...
    0.3242; 0.3112; 0.4103; 0.3910; ...
    0.4119; 0.3776; 0.4052; 0.3819; ...
    0.3338; 0.3315; 0.4399; 0.4205; ...
    0.4320; 0.4228; 0.4361; 0.4223; ...
    0.3244; 0.3146; 0.4087; 0.3899; ...
    0.4074; 0.3827; 0.4083; 0.3875];
reportedSD = [ ...
    0.0226; 0.0218; 0.0303; 0.0352; ...
    0.0311; 0.0302; 0.0287; 0.0336; ...
    0.0201; 0.0216; 0.0293; 0.0337; ...
    0.0270; 0.0301; 0.0280; 0.0274; ...
    0.0236; 0.0266; 0.0276; 0.0363; ...
    0.0316; 0.0345; 0.0353; 0.0363];
reported = table(design, model, M, reportedMean, reportedSD, ...
    'VariableNames', { ...
    'Design', 'Model', 'M', 'ReportedMean', 'ReportedSD'});
end

function write_latex_rows(summary, outputFile)
fileId = fopen(outputFile, 'w');
if fileId < 0
    error('FARQDA:OutputFile', ...
        'Could not create the TeX output file.');
end
cleanup = onCleanup(@() fclose(fileId));
for row = 1:height(summary)
    fprintf(fileId, ...
        '%s & %d & %d & %.4f (%.4f) \\\\\n', ...
        strrep(summary.Design{row}, '_', ' '), ...
        summary.Model(row), summary.M(row), ...
        summary.MeanRisk(row), summary.SDRisk(row));
end
end
