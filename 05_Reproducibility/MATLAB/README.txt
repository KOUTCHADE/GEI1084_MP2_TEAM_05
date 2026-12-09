Reference MATLAB figee (INIT.1)
uplink_massive_MIMO_detection.m : script fourni par l'enseignant, modifie par l'equipe :
  - mp2_identity() puis rng(seed,'twister') avant tout tirage (realisation figee) ;
  - detection NSE2 avec Ainv2 (le script d'origine utilisait Ainv aux lignes 90-91) ;
  - export de H, A, D^-1, T1, T2, A^-1_(2), Y, Xhat et d'une sentinelle dans ref\ (exporter_bin.m),
    et sauvegarde de reference_MP2.mat.
exporter_bin.m : ecrit une matrice en double, ordre column-major, avec un fichier .hdr.
mp2_identity.m : MP2_TOKEN / SEED a partir de GEI1084_PC8 (voir ../MP2_identity.txt).
