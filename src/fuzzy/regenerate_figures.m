%% Regenerate the figures that were saved empty (no GA re-run needed)
clear; close all;
load('fis_inputs.mat');      % X, err, tr, va
load('ga_results.mat');      % histA, FB, seeds
fisHand = readfis('fis_handdesigned.fis');
names = {'scarcity', 'disagreement', 'intra'};

% 1) Membership functions of the hand-designed FIS
f1 = figure('Position', [100 100 1000 600]);
for k = 1:3, subplot(2, 2, k); plotmf(fisHand, 'input', k); title(['Input: ' names{k}]); end
subplot(2, 2, 4); plotmf(fisHand, 'output', 1); title('Output: confidence');
save_fig(f1, 'fis_membership_functions.png');

% 2) Risk-coverage curve on the validation set
conf = evalfis(fisHand, X);
f2 = figure; hold on;
e = err(va);
plot_rc(conf(va), e, 'Hand-designed FIS');
plot_rc(1 - X(va, 1), e, 'Scarcity only');
plot_rc(-e, e, 'Oracle');
yline(mean(e), '--', 'Random', 'HandleVisibility', 'off');
xlabel('Coverage (fraction of most confident predictions kept)');
ylabel('Mean absolute error of kept predictions (years)');
title('Risk-coverage curve (validation set)'); legend('Location', 'northwest'); grid on;
save_fig(f2, 'risk_coverage_val.png');

% 3) GA convergence (configuration A, 3 seeds)
f3 = figure; hold on;
for i = 1:numel(histA), plot(histA{i}, 'LineWidth', 1.5, 'DisplayName', sprintf('Seed %d', seeds(i))); end
xlabel('Generation'); ylabel('Best training AURC (years)');
title('Convergence of configuration A'); legend; grid on;
save_fig(f3, 'ga_convergence.png');

% 4) Pareto front (configuration B)
f4 = figure;
scatter(FB(:, 2), FB(:, 1), 40, 'filled');
xlabel('Number of active rules'); ylabel('Training AURC (years)');
title('Configuration B: Pareto front (NSGA-II)'); grid on;
save_fig(f4, 'ga_pareto.png');

% Check that every file now has content
d = dir('*.png');
disp(table({d.name}', round([d.bytes]' / 1024, 1), 'VariableNames', {'File', 'SizeKB'}))

%% --- Local functions ---
function save_fig(fig, fname)
drawnow;  pause(1);                          % make sure the figure is fully rendered first
exportgraphics(fig, fname, 'Resolution', 200);
end

function plot_rc(conf, err, label)
[~, idx] = sort(conf, 'descend');
risk = cumsum(err(idx)) ./ (1:numel(err))';
plot((1:numel(err)) / numel(err), risk, 'LineWidth', 1.5, 'DisplayName', label);
end