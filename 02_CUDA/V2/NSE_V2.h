#pragma once

// GEI1084 - Mini-projet 2 - V2 : reconception exploitant la structure diagonale.
//
// Rappel de la derivation (V2.1).
//
//   T1 = D^-1 E ,  D^-1 diagonale
//       (T1)ij = somme_k (D^-1)ik Ekj
//   Or (D^-1)ik = 0 pour tout k different de i. Un seul terme de la somme survit :
//       (T1)ij = (D^-1)ii * Eij          -> mise a l'echelle de la LIGNE i
//
//   T2 = T1 D^-1
//       (T2)ij = somme_k (T1)ik (D^-1)kj = (T1)ij * (D^-1)jj
//                                        -> mise a l'echelle de la COLONNE j
//
// Deux organisations CUDA sont fournies (V2.3), toutes deux a un fil par element :
//
//   Organisation A : D^-1 reste une matrice K x K.
//                    Interface identique a V1, harnais de validation inchange.
//                    Defaut identifie avant codage : au noyau de colonne, un warp
//                    lit Dinv[col*N + col], donc des adresses espacees de N+1
//                    flottants. Acces non coalesce.
//
//   Organisation B : D^-1 est reduite a un vecteur de K flottants.
//                    4096 octets deviennent 128 octets, et le noyau d'inversion
//                    ecrit K valeurs au lieu de K^2 dont K^2-K zeros.
//                    Le warp lit dinv[col], adresses consecutives : coalesce.
//
// Ce qui est volontairement laisse a V3 (V2.8) : fusionner les deux noyaux en un
// seul, (T2)ij = di * Eij * dj, supprimerait la matrice T1. On ne le fait pas ici,
// parce que T1 est exporte par MATLAB et sert de point de controle de validation.
// V2 doit d'abord prouver T1 ; V3 pourra ensuite le supprimer.

#include "cuda_helpers.h"

// ---------------------------------------------------------------------------
// Organisation A : la diagonale inverse reste une matrice N x N
// ---------------------------------------------------------------------------

// T1[i][j] = Dinv[i][i] * E[i][j]
LaunchCfg launch_scale_rows_by_diag(
    const float* d_Dinv,
    const float* d_E,
    float* d_T1,
    int N);

// T2[i][j] = T1[i][j] * Dinv[j][j]
LaunchCfg launch_scale_cols_by_diag(
    const float* d_T1,
    const float* d_Dinv,
    float* d_T2,
    int N);

// ---------------------------------------------------------------------------
// Organisation B : la diagonale inverse est un vecteur de N flottants
// ---------------------------------------------------------------------------

// dinv[i] = 1 / D[i][i]
LaunchCfg launch_inverse_diagonal_vector(
    const float* d_D,
    float* d_dinv,
    int N);

// T1[i][j] = dinv[i] * E[i][j]
LaunchCfg launch_scale_rows_by_vec(
    const float* d_dinv,
    const float* d_E,
    float* d_T1,
    int N);

// T2[i][j] = T1[i][j] * dinv[j]
LaunchCfg launch_scale_cols_by_vec(
    const float* d_T1,
    const float* d_dinv,
    float* d_T2,
    int N);

// Ainv2[i][j] = (i == j ? dinv[i] : 0) - T2[i][j]
// Remplace la soustraction matricielle de V1 lorsque D^-1 est un vecteur.
LaunchCfg launch_ainv2_from_vec(
    const float* d_dinv,
    const float* d_T2,
    float* d_Ainv2,
    int N);
