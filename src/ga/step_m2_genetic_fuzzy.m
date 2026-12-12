%% Step M2: Genetic optimisation of the fuzzy confidence system (two GA configurations)
clear; clc; close all;
global GA_HIST

load('fis_inputs.mat');                       % X, err, tr, va from Step M1
fis0 = readfis('fis_handdesigned.fis');
nR = numel(fis0.Rules);
nVar = 9 + nR;                                 % 9 MF genes + one weight per rule
lb = [0.05 * ones(1, 9), zeros(1, nR)];
ub = [0.95 * ones(1, 9), ones(1, nR)];
p_hand = [repmat([0.05 0.5 0.95], 1, 3), ones(1, nR)];   % the hand-designed system as a chromosome
evo = evalfisOptions('NoRuleFiredMessage', 'none', 'OutOfRangeInputValueMessage', 'none', ...
                     'EmptyOutputFuzzySetMessage', 'none');

fit_train = @(p) aurc(evalfis(set_params(fis0, p), X(tr, :), evo), err(tr));
score     = @(p, m) aurc(evalfis(set_params(fis0, p), X(m, :), evo), err(m));

%% Configuration A: single-objective GA, 3 seeds
optsA = optimoptions('ga', 'PopulationSize', 40, 'MaxGenerations', 50, 'EliteCount', 2, ...
    'CrossoverFraction', 0.8, 'InitialPopulationMatrix', p_hand, ...
    'OutputFcn', @ga_recorder, 'Display', 'off');
seeds = [1 2 3];
pA = zeros(numel(seeds), nVar);  histA = cell(1, numel(seeds));
for i = 1:numel(seeds)
    rng(seeds(i));  GA_HIST = [];
    tic; pA(i, :) = ga(fit_train, nVar, [], [], [], [], lb, ub, [], optsA);
    histA{i} = GA_HIST;
    fprintf('Config A, seed %d: train AURC %.3f, val AURC %.3f (%.0f s)\n', ...
        seeds(i), score(pA(i, :), tr), score(pA(i, :), va), toc);
end

%% Configuration B: multi-objective GA (NSGA-II based) - AURC vs number of active rules
objB = @(p) [fit_train(p), sum(p(10:end) > 0.1)];
optsB = optimoptions('gamultiobj', 'PopulationSize', 60, 'MaxGenerations', 50, ...
    'InitialPopulationMatrix', p_hand, 'Display', 'off');
rng(1); tic;
[PB, FB] = gamultiobj(objB, nVar, [], [], [], [], lb, ub, [], optsB);
[~, iBest] = min(FB(:, 1));  pB = PB(iBest, :);
fprintf('Config B: %d Pareto solutions; best-AURC solution uses %d rules, train %.3f, val %.3f (%.0f s)\n', ...
    size(PB, 1), FB(iBest, 2), score(pB, tr), score(pB, va), toc);

%% Comparison table (gain = share of the possible improvement over random)
rnd = [mean(err(tr)), mean(err(va))];
orc = [aurc(-err(tr), err(tr)), aurc(-err(va), err(va))];
g = @(a) round(100 * (rnd - a) ./ (rnd - orc), 1);
rowsN = {'Scarcity only'; 'Hand-designed FIS'; 'GA-A seed 1'; 'GA-A seed 2'; 'GA-A seed 3'; 'GA-B best AURC'};
A = [aurc(1 - X(tr, 1), err(tr)), aurc(1 - X(va, 1), err(va));
     score(p_hand, tr), score(p_hand, va)];
for i = 1:3, A(end + 1, :) = [score(pA(i, :), tr), score(pA(i, :), va)]; end
A(end + 1, :) = [score(pB, tr), score(pB, va)];
G = cell2mat(arrayfun(@(i) g(A(i, :)), (1:size(A, 1))', 'UniformOutput', false));
Tres = table(round(A(:, 1), 3), round(A(:, 2), 3), G(:, 1), G(:, 2), 'RowNames', rowsN, ...
    'VariableNames', {'AURC_train', 'AURC_val', 'GainPct_train', 'GainPct_val'});
disp(Tres)
fprintf('GA-A val gain over 3 seeds: mean %.1f%%, SD %.1f%%\n', mean(G(3:5, 2)), std(G(3:5, 2)));
writetable(Tres, 'ga_results.csv', 'WriteRowNames', true);

%% Figures
figure; hold on;
for i = 1:3, plot(histA{i}, 'LineWidth', 1.5, 'DisplayName', sprintf('Seed %d', seeds(i))); end
xlabel('Generation'); ylabel('Best training AURC (years)');
title('Convergence of configuration A'); legend; grid on;
exportgraphics(gcf, 'ga_convergence.png', 'Resolution', 200);

figure;
scatter(FB(:, 2), FB(:, 1), 40, 'filled');
xlabel('Number of active rules'); ylabel('Training AURC (years)');
title('Configuration B: Pareto front (NSGA-II)'); grid on;
exportgraphics(gcf, 'ga_pareto.png', 'Resolution', 200);

[~, iA] = min(A(3:5, 1));  fisBest = set_params(fis0, pA(iA, :));
figure('Position', [100 100 1000 600]);
nm = {'scarcity', 'disagreement', 'intra'};
for k = 1:3, subplot(2, 2, k); plotmf(fisBest, 'input', k); title(['GA-optimised input: ' nm{k}]); end
subplot(2, 2, 4); bar(pA(iA, 10:end)); ylim([0 1]); xlabel('Rule'); ylabel('Weight'); title('GA-optimised rule weights');
exportgraphics(gcf, 'ga_best_fis.png', 'Resolution', 200);

writeFIS(fisBest, 'fis_ga_best');
save('ga_results.mat', 'pA', 'pB', 'PB', 'FB', 'histA', 'seeds');
disp('Saved: fis_ga_best.fis, ga_results.mat, ga_results.csv, three figures');

%% --- Local functions ---
function fis = set_params(fis, p)
    % Genes 1-9: [left, peak, right] of the "medium" MF of each input (sorted to keep a valid triangle)
    for k = 1:3
        q = sort(p(3 * k - 2:3 * k));
        fis.Inputs(k).MembershipFunctions(1).Parameters = [-1, 0, q(2)];
        fis.Inputs(k).MembershipFunctions(2).Parameters = q;
        fis.Inputs(k).MembershipFunctions(3).Parameters = [q(2), 1, 2];
    end
    % Genes 10-19: rule weights
    for r = 1:numel(fis.Rules)
        fis.Rules(r).Weight = p(9 + r);
    end
end

function a = aurc(conf, err)
    [~, idx] = sort(conf, 'descend');
    risk = cumsum(err(idx)) ./ (1:numel(err))';
    a = mean(risk);
end

function [state, options, optchanged] = ga_recorder(options, state, flag)
    % Stores the best fitness of every generation for the convergence plot
    global GA_HIST
    optchanged = false;
    if any(strcmp(flag, {'init', 'iter'}))
        GA_HIST(end + 1) = min(state.Score);
    end
end