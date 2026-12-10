# GEI1084 - Mini-projet 2 - Equipe 05

Detection Massive-MIMO en liaison montante : approximation de Neumann d'ordre 2
et acceleration GPU.

TEAM = 05   MP2_TOKEN = MP2-CAC3D96B   SEED = 1906604014

La derivation de ces deux valeurs est decrite dans `05_Reproducibility/MP2_identity.txt`.
Les huit chiffres d'entree ne figurent dans aucun fichier du depot.

---

## 1. Ce que contient le depot

| Dossier | Contenu |
|---|---|
| `01_Report/` | Rapport final (PDF) et presentation de l'equipe |
| `02_CUDA/V1 V2 V3 V4/` | Sources CUDA, un dossier par version |
| `03_Validation/` | Comparaisons MATLAB, validation systeme, sanitizers |
| `04_Performance/` | CUDA Events, Nsight Compute, debit V4 |
| `05_Reproducibility/` | Identite figee, MATLAB de reference, environnement, build, execution |
| `06_BCAPG/` | Matrices et journaux exiges par la grille |
| `07_Repository/` | Information sur le depot et les branches |

## 2. Equipe et branches

| Membre | Perimetre | Branche |
|---|---|---|
| Rodrigue Koutchade | Sections 1 a 3, SYS.1, analyse consolidee, decision, integration | `sections-1-3` |
| Andre Kevin Omouala | V1 (implementation generique) | `v1` |
| Caleb Kalamata Katambwe | V2 (structure diagonale) | `V2` |
| Raissa Fatah Djappi | V3 (fusion) | `raissa_v3` |
| Assoumou Faustin Koffi | V4 (plusieurs canaux, flux CUDA) | `MARC_V4_Traitement-de-plusieurs-canaux` |

Chaque branche n'ecrit que dans les sous-dossiers de son perimetre. Les cinq
branches ont ete fusionnees dans `main` le 2026-12-09 ; `main` contient la
version remise.

## 3. La chaine calculee

Le detecteur ZF exact demande l'inverse de la matrice de Gram `A = H^T H`
de taille `32 x 32`. L'approximation de Neumann d'ordre 2 la remplace par

```
A^-1(2) = D^-1 - D^-1 E D^-1        avec D = diag(diag(A))  et  E = A - D
```

calculee en quatre etapes :

```
D^-1  ->  T1 = D^-1 E  ->  T2 = T1 D^-1  ->  A^-1(2) = D^-1 - T2
```

Les quatre versions calculent toutes cette meme chaine. Elles different par
l'organisation des noyaux, pas par le resultat.

## 4. Pre-requis

| Element | Version utilisee |
|---|---|
| GPU | NVIDIA GeForce RTX 2080 Ti, capacite de calcul 7.5 |
| CUDA Toolkit | 11.2 |
| Compilateur hote | MSVC, Visual Studio 2019, invite x64 Native Tools |
| MATLAB | utilise pour produire la reference figee, pas pour executer les versions CUDA |

## 5. Reproduire les resultats

Les instructions completes sont dans `05_Reproducibility/build_instructions.txt`
et `05_Reproducibility/run_instructions.txt`. En resume, pour une version :

```
cd 02_CUDA\V2
build_v2.bat
run_v2.bat
```

Chaque version produit ses fichiers CSV de validation et de chronometrage,
ainsi que les journaux Compute Sanitizer et un profil Nsight Compute.
Ces fichiers sont ensuite ranges dans `03_Validation/` et `04_Performance/`.

## 6. Ce qui n'est pas dans le depot

Conformement a l'enonce :

- le script MATLAB fourni par l'enseignant et la presentation PowerPoint ne
  sont pas remis comme travaux originaux ; seule la version modifiee par
  l'equipe figure dans `05_Reproducibility/MATLAB/` ;
- les caches de compilation Visual Studio (`.vs/`, `x64/`, `*.obj`, `*.exe`)
  sont exclus par `.gitignore` ;
- les huit chiffres servant a deriver `MP2_TOKEN` et `SEED` ne sont inscrits
  nulle part ; ils sont fournis localement par la variable d'environnement
  `GEI1084_PC8`.
