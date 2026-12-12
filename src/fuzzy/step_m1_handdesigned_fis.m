%% Step M1: Hand-designed Mamdani fuzzy confidence system + risk-coverage evaluation
clear; clc; close all;

T = readtable('predictions.csv');
tr = strcmp(T.split, 'train');
va = strcmp(T.split, 'val');      % test set is NOT used until the final evaluation
err = T.abs_error;

% --- Inputs: all oriented so that a higher value means a riskier prediction ---
raw.scarcity     = -T.train_density;          % fewer training subjects near the predicted age
raw.disagreement = T.modality_disagreement;   % T1, T2 and PD disagree
raw.intra        = T.intra_uncertainty;       % slices within a modality disagree
names = {'scarcity', 'disagreement', 'intra'};

% Scale each input to [0, 1] using the 5th-95th percentile of the TRAINING set only
X = zeros(height(T), 3);
for k = 1:3
    x = raw.(names{k});
    lo = prctile(x(tr), 5);  hi = prctile(x(tr), 95);
    X(:, k) = min(max((x - lo) / (hi - lo), 0), 1);
end

% --- Build the Mamdani FIS: 3 inputs, 1 output, 3 triangular MFs each ---
fis = mamfis('Name', 'confidence_fis', 'AndMethod', 'min', 'DefuzzificationMethod', 'centroid');
for k = 1:3
    fis = addInput(fis, [0 1], 'Name', names{k});
    fis = addMF(fis, names{k}, 'trimf', [-0.5 0 0.5], 'Name', 'low');
    fis = addMF(fis, names{k}, 'trimf', [0 0.5 1],    'Name', 'medium');
    fis = addMF(fis, names{k}, 'trimf', [0.5 1 1.5],  'Name', 'high');
end
fis = addOutput(fis, [0 1], 'Name', 'confidence');
fis = addMF(fis, 'confidence', 'trimf', [-0.5 0 0.5], 'Name', 'low');
fis = addMF(fis, 'confidence', 'trimf', [0 0.5 1],    'Name', 'medium');
fis = addMF(fis, 'confidence', 'trimf', [0.5 1 1.5],  'Name', 'high');

% --- 10 expert rules (data scarcity is the dominant signal in our diagnostics) ---
rules = [ ...
    "scarcity==high => confidence=low (1)"
    "scarcity==low & disagreement==low & intra==low => confidence=high (1)"
    "scarcity==low & disagreement==low => confidence=high (1)"
    "scarcity==medium & disagreement==low => confidence=medium (1)"
    "disagreement==high => confidence=low (1)"
    "scarcity==medium & disagreement==medium => confidence=medium (1)"
    "scarcity==low & disagreement==medium => confidence=medium (1)"
    "intra==high & disagreement==high => confidence=low (1)"
    "scarcity==medium & intra==high => confidence=low (1)"
    "scarcity==low & intra==medium => confidence=medium (1)"];
fis = addRule(fis, rules);

conf = evalfis(fis, X);

% --- Evaluate with AURC (lower = better) on train (out-of-fold) and validation ---
sets = {'train', tr; 'val', va};
methods = {'Random (expected)', 'Scarcity only', 'Disagreement only', 'Intra only', ...
           'Hand-designed FIS', 'Oracle (best possible)'};
R = zeros(numel(methods), 2);
for s = 1:2
    m = sets{s, 2};  e = err(m);
    R(1, s) = mean(e);                       % random ordering gives the mean error on average
    R(2, s) = aurc(1 - X(m, 1), e);
    R(3, s) = aurc(1 - X(m, 2), e);
    R(4, s) = aurc(1 - X(m, 3), e);
    R(5, s) = aurc(conf(m), e);
    R(6, s) = aurc(-e, e);                   % ordering by the true error itself
end
results = array2table(round(R, 3), 'RowNames', methods, 'VariableNames', {'AURC_train', 'AURC_val'});
disp(results)
% Share of the possible improvement over random that each method achieves
gain = (R(1, :) - R) ./ (R(1, :) - R(6, :));
disp(array2table(round(100 * gain, 1), 'RowNames', methods, ...
    'VariableNames', {'GainPct_train', 'GainPct_val'}))

% --- Figures for the report ---
figure('Position', [100 100 1000 600]);
for k = 1:3
    subplot(2, 2, k); plotmf(fis, 'input', k); title(['Input: ' names{k}]);
end
subplot(2, 2, 4); plotmf(fis, 'output', 1); title('Output: confidence');
exportgraphics(gcf, 'fis_membership_functions.png', 'Resolution', 200);

figure; hold on;
m = va; e = err(m);
plot_rc(conf(m), e, 'Hand-designed FIS');
plot_rc(1 - X(m, 1), e, 'Scarcity only');
plot_rc(-e, e, 'Oracle');
yline(mean(e), '--', 'Random');
xlabel('Coverage (fraction of most confident predictions kept)');
ylabel('Mean absolute error of kept predictions (years)');
title('Risk-coverage curve (validation set)'); legend('Location', 'northwest'); grid on;
exportgraphics(gcf, 'risk_coverage_val.png', 'Resolution', 200);

writeFIS(fis, 'fis_handdesigned');
save('fis_inputs.mat', 'X', 'err', 'tr', 'va');
disp('Saved: fis_handdesigned.fis, fis_inputs.mat, two figures');

%% --- Local functions ---
function a = aurc(conf, err)
    % Area under the risk-coverage curve: sort by confidence (high first), average the running mean error
    [~, idx] = sort(conf, 'descend');
    risk = cumsum(err(idx)) ./ (1:numel(err))';
    a = mean(risk);
end

function plot_rc(conf, err, label)
    [~, idx] = sort(conf, 'descend');
    risk = cumsum(err(idx)) ./ (1:numel(err))';
    plot((1:numel(err)) / numel(err), risk, 'LineWidth', 1.5, 'DisplayName', label);
end