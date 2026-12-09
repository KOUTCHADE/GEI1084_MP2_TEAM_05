GEI1084 - Mini-projet 2 - V2
Reconception exploitant la structure diagonale

TEAM = 05       MP2_TOKEN = MP2-CAC3D96B       SEED = 1906604014
========================================================================


1. CE QUE FAIT V2
------------------------------------------------------------------------
V1 calcule T1 = D^-1 E et T2 = T1 D^-1 avec deux produits matriciels
complets, par le noyau generique mm_k1_element du laboratoire 6. Comme
D^-1 est diagonale, 31 des 32 termes de chaque somme sont des zeros
exacts :

    (T1)ij = (D^-1)ii * Eij        mise a l'echelle de la LIGNE i
    (T2)ij = (T1)ij * (D^-1)jj     mise a l'echelle de la COLONNE j

    V1 : 2 produits x 1024 elements x 32 termes = 65 536 multiplications
    V2 : 2 mises a l'echelle x 1024 elements    =  2 048 multiplications

Soit un facteur 32, et un passage de O(K^3) a O(K^2).

Cette simplification ne depend d'aucune propriete numerique de A. Elle
decoule du seul fait que D = diag(diag(A)) est diagonale par
construction, donc elle vaut pour toute realisation du canal.


2. DEUX ORGANISATIONS, MESUREES TOUTES LES DEUX
------------------------------------------------------------------------
V2A : D^-1 reste une matrice 32 x 32.
      Interface identique a V1.
      Defaut identifie avant codage : au noyau de colonne, le warp lit
      Dinv[col*N + col], adresses espacees de N+1 flottants, donc acces
      non fusionne.

V2B : D^-1 devient un vecteur de 32 flottants.
      4096 octets deviennent 128 octets ; le noyau d'inversion ecrit 32
      valeurs au lieu de 1024, dont 992 zeros.
      Le warp lit dinv[col], adresses consecutives, acces fusionne.

Les noyaux 1 et 4 sont ceux de V1 dans les trois chaines. C'est voulu :
la comparaison ne doit porter que sur les noyaux 2 et 3.


3. FICHIERS
------------------------------------------------------------------------
Ecrits pour V2
    NSE_V2.h                declarations et derivation commentee
    NSE_V2_Scaling.cu       six noyaux, V2A et V2B
    host_main_v2.cpp        hote unique, trois chaines, protocole commun
    build_v2.bat
    run_v2.bat
    measurement_protocol.txt

Repris des branches de l'equipe
    cuda_helpers.h          Lab 6
    MP2_identity.h          branche sections-1-3
    NSE_V1.h                branche V1
    NSE_InverseDiagonale.cu branche V1, noyau 1
    NSE_Subtract.cu         branche V1, noyau 4
    MM_K1_Element.cu        Lab 6, utilise par la chaine V1
    ref\                    A, Dinv, T1, T2, Ainv2, H, sentinelle


4. CONSTRUIRE ET EXECUTER
------------------------------------------------------------------------
Invite : x64 Native Tools Command Prompt for VS 2019, placee dans ce
dossier.

    set GEI1084_PC8=<vos huit chiffres>
    build_v2.bat
    run_v2.bat

Deux modes :
    v2.exe              validation + chronometrage complet
    v2.exe validate     validation seule, douze noyaux lances
                        C'est ce mode que run_v2.bat passe aux sanitizers
                        et a Nsight Compute.

GEI1084_PC8 ne sert qu'a afficher MP2_TOKEN et SEED. Elle n'est jamais
ecrite dans un fichier remis. Si elle n'est pas definie, le programme
s'execute quand meme et le signale.

Details et depannage : voir 05_Reproducibility/build_instructions.txt et
run_instructions.txt.


5. CE QUE PRODUIT v2.exe
------------------------------------------------------------------------
    v2_validation.csv        en-tete du gabarit officiel :
                             quantity,max_abs_error,relative_frobenius_error,status
                             16 lignes : V2A et V2B, contre MATLAB et contre V1
    v2_timing.csv            une ligne par repetition et par chaine
    v2_timing_summary.csv    moyennes par etape et gain par rapport a V1
    Ainv2_V2.bin / .hdr      resultat en FP64 column-major, relisible par MATLAB


6. RESULTATS MESURES
------------------------------------------------------------------------
Validation sur la realisation figee, calcul en FP32.

    V2A et V2B contre MATLAB
        Dinv    E_max = 3,520e-10
        T1      E_max = 1,563e-08
        T2      E_max = 6,976e-11
        Ainv2   E_max = 3,520e-10
        erreur relative de Frobenius de l'ordre de 5e-08 partout

    V2A et V2B contre V1
        les quatre matrices : E_max = 0,000000e+00, exactement.

Les ecarts contre MATLAB sont au niveau de l'epsilon machine du float,
1,19e-07 : V2 est exacte a la precision du type. L'egalite bit a bit avec
V1 n'est pas une coincidence : les 31 termes supprimes de chaque somme
sont des zeros exacts, et ajouter un zero exact ne modifie aucun bit.

Sanitizers, mode validate
    memcheck   0 errors
    racecheck  0 hazards
    synccheck  0 errors

Chronometrage, chaine enchainee, 1000 executions consecutives

    V1    33,471 us par chaine    gain 1,000
    V2A   32,000 us par chaine    gain 1,046
    V2B   31,838 us par chaine    gain 1,051

Nsight Compute, somme des quatre noyaux et trafic global

    V1    16,99 us    8 480 secteurs    265,0 Ko
    V2A   14,92 us    1 120 secteurs     35,0 Ko
    V2B    8,75 us      528 secteurs     16,5 Ko

La prediction de la section 5.3 du rapport est confirmee : le noyau
scale_cols_by_diag de l'organisation A affiche 10,00 secteurs par
requete, la plus mauvaise valeur des douze noyaux profiles.
scale_cols_by_vec, qui lit dinv[col], retombe a 3,00.


7. LE POINT CENTRAL
------------------------------------------------------------------------
Le travail est divise par 32, le trafic global par 16,1, la duree des
noyaux par 1,94, et la chaine complete par 1,05 seulement.

Premiere raison : le travail supprime ne coutait presque rien. Une chaine
fait quatre lancements pour environ 33,5 us, soit 8,4 us par lancement.
Les 63 488 multiplications supprimees representent quelques nanosecondes
sur une 2080 Ti. Le profil le confirme : sm__throughput ne depasse jamais
1,35 pour cent dans aucun des douze noyaux. Le GPU n'etait pas en train
de calculer, il attendait.

Preuve directe dans le profil : inverse_diagonal_vector traite 32
elements en 2,21 us, inverse_diagonal en traite 1024 en 2,24 us. Facteur
32 sur le travail, trois pour cent sur le temps.

Seconde raison : le gain reel vient du trafic memoire, et il est noye
dans le cout de lancement. V2B ne devance V2A que de 0,5 pour cent alors
que son trafic est deux fois moindre.

Conclusion pour la tache V2.8 : le levier suivant n'est pas moins de
calcul, c'est moins de lancements. C'est l'objet de V3.


8. TACHES DE L'ENONCE COUVERTES
------------------------------------------------------------------------
    V2.1  derivation                     NSE_V2.h, rapport 5.1
    V2.2  quantification O(K^3)/O(K^2)   rapport 5.2
    V2.3  deux organisations             V2A et V2B, rapport 5.3
    V2.4  choix et implementation        NSE_V2_Scaling.cu, rapport 5.4
    V2.5  validation MATLAB et V1        v2_validation.csv, rapport 5.5
    V2.6  mesure et profilage            v2_timing*.csv, v2_profile.ncu-rep
    V2.7  gain theorique contre mesure   rapport 5.6
    V2.8  ce qui reste inutile           rapport 5.7

Ce que V2 laisse volontairement a V3 : fusionner les noyaux 2 et 3 en un
seul, (T2)ij = di * Eij * dj, supprimerait la matrice T1. On ne le fait
pas ici parce que T1 est exporte par MATLAB et sert de point de controle
de validation. V2 doit d'abord prouver T1 ; V3 pourra ensuite le
supprimer.
