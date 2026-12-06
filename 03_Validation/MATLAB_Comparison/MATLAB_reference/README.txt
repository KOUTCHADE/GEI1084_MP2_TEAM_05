Reference MATLAB figee (INIT.1, section 3 du rapport)
MP2_TOKEN = MP2-CAC3D96B ; SEED = 1906604014 (voir 05_Reproducibility/MP2_identity.txt)
reference_MP2.mat : variables de la realisation figee (H, Y, A, D^-1, T1, T2, A^-1_(2), Xhat, ...)
Exports binaires (double, column-major, un .hdr par fichier) : ref/ (a copier dans le dossier ref de chaque version CUDA)
  sentinelle 4x3 : ordre memoire attendu 101 201 301 401 102 (verifie par v1.exe)
Resultats MATLAB a 15 dB : ZF BER 0, EVM RMS 4,76 %, max 15,5 % ; NSE2 BER 0, EVM RMS 16,2 %, max 55,7 %
Script MATLAB modifie (branche NSE2 explicite, lignes 90-91 corrigees, rng(SEED), export .bin) :
  05_Reproducibility/MATLAB/uplink_massive_MIMO_detection.m (+ exporter_bin.m, mp2_identity.m)
