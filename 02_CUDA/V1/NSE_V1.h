
#pragma once

#include "cuda_helpers.h"

// Calcul de l'inverse de la matrice diagonale D
LaunchCfg launch_inverse_diagonal(
    const float* d_D,
    float* d_Dinv,
    int N
);

// Soustraction matricielle : C = A - B
LaunchCfg launch_subtract(
    const float* d_A,
    const float* d_B,
    float* d_C,
    int N
);
