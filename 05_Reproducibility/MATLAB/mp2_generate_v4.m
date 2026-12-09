% mp2_generate_v4.m - GEI1084 MP2 : donnees d'entree du programme mp2.exe (V1-V4).
% Ecrit dans 02_CUDA/V4/data/ les fichiers lus par mp2_main.cpp, en ordre LIGNE-MAJEUR :
%   meta.txt, H.f32, ref_A.f64, ref_Dinv.f64, ref_T1.f64, ref_T2.f64, ref_Ainv2.f64,
%   Hbatch.f32 (B instances H(r), 256x32), ref_Ainv2_batch.f64 (B references 32x32, double).
% H(1) est le canal de la realisation figee (reference_MP2.mat) ; H(2..B) sont tires avec rng(SEED+1).
clear;
racine = fullfile(fileparts(mfilename('fullpath')), '..', '..');
R = load(fullfile(racine, '03_Validation', 'MATLAB_Comparison', 'MATLAB_reference', 'reference_MP2.mat'));
sortie = fullfile(racine, '02_CUDA', 'V4', 'data');
if ~exist(sortie, 'dir'), mkdir(sortie); end
N = 256; K = 32; B = 128;
assert(isequal(size(R.H), [N K]));

liste = {'H.f32', R.H, 'single'; 'ref_A.f64', R.A, 'double'; 'ref_Dinv.f64', R.Dinv, 'double';
         'ref_T1.f64', R.T1, 'double'; 'ref_T2.f64', R.T2, 'double'; 'ref_Ainv2.f64', R.Ainv2, 'double'};
for i = 1:size(liste, 1)
  fid = fopen(fullfile(sortie, liste{i,1}), 'w');
  fwrite(fid, liste{i,2}.', liste{i,3});   % transposition : ordre ligne-majeur
  fclose(fid);
end

rng(R.seed + 1, 'twister');
fH = fopen(fullfile(sortie, 'Hbatch.f32'), 'w');
fR = fopen(fullfile(sortie, 'ref_Ainv2_batch.f64'), 'w');
for r = 1:B
  if r == 1, Hr = R.H; else, Hr = randn(N, K); end
  A = Hr' * Hr; D = diag(diag(A)); E = A - D; Dinv = inv(D);
  Ainv2 = Dinv - Dinv * E * Dinv;
  fwrite(fH, Hr.', 'single');        % transposition : ordre ligne-majeur
  fwrite(fR, Ainv2.', 'double');
end
fclose(fH); fclose(fR);

fid = fopen(fullfile(sortie, 'meta.txt'), 'w');
fprintf(fid, 'SEED=%d\nN=%d\nK=%d\nB=%d\n', R.seed, N, K, B);
% Controle d'interface lu par mp2.exe --mode validate (indices MATLAB 1-bases)
fprintf(fid, 'H_1_2=%.9g\nH_2_1=%.9g\nH_256_32=%.9g\nSUM_H=%.9g\n', R.H(1,2), R.H(2,1), R.H(N,K), sum(R.H(:)));
fclose(fid);
fprintf('Donnees ecrites dans %s (B = %d)\n', sortie, B);
