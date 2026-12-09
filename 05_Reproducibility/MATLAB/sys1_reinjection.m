% sys1_reinjection.m - GEI1084 MP2, SYS.1 : validation systeme
% Reinjecte la matrice A^-1_(2) produite par chaque version CUDA (V1-V4)
% dans la meme realisation MATLAB (reference_MP2.mat, vraie SEED) et compare
% NSE2 CUDA a NSE2 MATLAB (cible) et a ZF exact (reference supplementaire) :
% BER, EVM RMS, EVM max, decisions differentes et constellations.
%
% A lancer depuis n'importe quel dossier : les chemins partent de la racine
% du depot (deux niveaux au-dessus de ce script).
% Sorties : 03_Validation/System_Level/sys1_system_validation.csv
%           03_Validation/System_Level/sys1_constellations.png

clear; close all;
racine = fullfile(fileparts(mfilename('fullpath')), '..', '..');
sortie = fullfile(racine, '03_Validation', 'System_Level');
if ~exist(sortie, 'dir'), mkdir(sortie); end

% --- Realisation de reference (meme H, meme bruit, memes symboles) ---
R = load(fullfile(racine, '03_Validation', 'MATLAB_Comparison', ...
                  'MATLAB_reference', 'reference_MP2.mat'));
M = 4; K = 32; k = log2(M); n = 3000*k*K;
H = R.H; Y = R.receivedSignalK; s = R.dataMod(:);
rng(R.seed, 'twister');                 % memes bits que le script principal
dataIn = randi([0 1], n, 1);
assert(isequal(qamdemod(s, M, 'bin'), bi2de(reshape(dataIn, n/k, k))), ...
       'Les bits regeneres ne correspondent pas a dataMod : mauvaise SEED ?');
Z = H' * Y;                             % filtre adapte, commun a tous

% --- Detecteurs a comparer : {nom, fichier (relatif a la racine), type} ---
% Adapter les chemins si un membre a range son export ailleurs.
cuda = {
  'V1', fullfile('03_Validation','MATLAB_Comparison','V1','Ainv2_V1.bin'), 'double'
  'V2', fullfile('03_Validation','MATLAB_Comparison','V2','Ainv2_V2.bin'), 'double'
  'V3', fullfile('03_Validation','MATLAB_Comparison','V3','Ainv2_V3.bin'), 'double'
  'V4', fullfile('05_Reproducibility','logs','ainv2_V4_s1_r1.f32'),        'single'
};
noms = {'ZF exact', 'NSE2 MATLAB'};
mats = {R.Ainv, R.Ainv2};
for i = 1:size(cuda, 1)
  f = fullfile(racine, cuda{i,2});
  if ~exist(f, 'file')
    warning('SYS1:absent', '%s : fichier absent (%s), version ignoree.', cuda{i,1}, cuda{i,2});
    continue;
  end
  fid = fopen(f, 'r'); v = fread(fid, inf, cuda{i,3}); fclose(fid);
  assert(numel(v) == K*K, '%s : %d valeurs lues au lieu de %d.', cuda{i,1}, numel(v), K*K);
  noms{end+1} = ['NSE2 CUDA ' cuda{i,1}];          %#ok<SAGROW>
  mats{end+1} = reshape(double(v), K, K);          %#ok<SAGROW> % column-major
end

% --- Metriques systeme ---
Pref = mean(abs(s).^2);                 % normalisation de comm.EVM (puissance moyenne de reference)
Xnse = R.Ainv2 * Z;  dnse = qamdemod(Xnse(:), M, 'bin');
nb = numel(noms);
T = cell(nb, 9);
X = cell(nb, 1);
for i = 1:nb
  X{i} = mats{i} * Z;  x = X{i}(:);
  d = qamdemod(x, M, 'bin');
  bits = de2bi(d, k);  [nerr, ber] = biterr(dataIn, bits(:));
  e2 = abs(x - s).^2;
  dA = mats{i} - R.Ainv2;
  T(i,:) = {noms{i}, ber, nerr, 100*sqrt(mean(e2)/Pref), 100*sqrt(max(e2)/Pref), ...
            nnz(d ~= dnse), max(abs(x - Xnse(:))), max(abs(dA(:))), norm(dA,'fro')/norm(R.Ainv2,'fro')};
  fprintf('%-16s BER=%.2e (%d err)  EVM RMS=%.3f %%  EVM max=%.3f %%  decisions!=NSE2=%d  max|Xhat-Xhat_NSE2|=%.2e  max|dAinv2|=%.2e  relF(Ainv2)=%.2e\n', T{i,:});
end

fid = fopen(fullfile(sortie, 'sys1_system_validation.csv'), 'w');
fprintf(fid, 'detector,BER,bit_errors,EVM_rms_pct,EVM_max_pct,decisions_diff_vs_NSE2_MATLAB,max_abs_Xhat_diff_vs_NSE2_MATLAB,max_abs_Ainv2_diff,relF_Ainv2_diff\n');
for i = 1:nb
  fprintf(fid, '%s,%.6e,%d,%.4f,%.4f,%d,%.6e,%.6e,%.6e\n', T{i,:});
end
fclose(fid);

% --- Constellations ---
fig = figure('Position', [100 100 1200 700]);
nc = ceil(nb/2);
for i = 1:nb
  subplot(2, nc, i);
  plot(real(X{i}(:)), imag(X{i}(:)), '.', 'MarkerSize', 1); hold on;
  plot(real(s), imag(s), 'k*', 'MarkerSize', 8); axis equal; grid on;
  xlim([-2.5 2.5]); ylim([-2.5 2.5]);
  title(sprintf('%s\nEVM %.2f %% / max %.2f %%', noms{i}, T{i,4}, T{i,5}));
  xlabel('En phase'); ylabel('Quadrature');
end
print(fig, fullfile(sortie, 'sys1_constellations.png'), '-dpng', '-r150');
fprintf('\nEcrit : %s\n', fullfile(sortie, 'sys1_system_validation.csv'));
