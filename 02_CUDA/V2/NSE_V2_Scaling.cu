// GEI1084 - Mini-projet 2 - V2 : noyaux de mise a l'echelle diagonale.
//
// Chaque noyau remplace un produit matriciel complet du Lab 6 (mm_k1_element)
// par une multiplication par un seul scalaire.
//
//   V1 : 2 GEMM  x 1024 elements x 32 produits = 65 536 multiplications
//   V2 : 2 mises a l'echelle x 1024 elements   =  2 048 multiplications
//
// Le mappage des fils est identique a celui de V1 (bloc 16 x 16, grille plafond)
// afin que la comparaison V1/V2 ne porte que sur l'operation, et non sur la
// geometrie de lancement.

#include "NSE_V2.h"

// Taille de bloc 2D, identique a mm_k1_element du Lab 6 (256 fils, multiple de 32).
static const int V2_BX = 16;
static const int V2_BY = 16;

// ===========================================================================
// Organisation A : D^-1 reste une matrice N x N
// ===========================================================================

// threadIdx.x -> colonne, threadIdx.y -> ligne.
// Lecture de E[row*N + col] : col varie dans le warp -> adresses consecutives,
// acces coalesce.
// Lecture de Dinv[row*N + row] : ne depend pas de threadIdx.x -> adresse unique
// pour les 16 fils d'une meme ligne, servie par diffusion.
__global__ void scale_rows_by_diag(const float* __restrict__ Dinv,
                                   const float* __restrict__ E,
                                   float* __restrict__ T1,
                                   int N)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= N || col >= N) return;

    T1[row * N + col] = Dinv[row * N + row] * E[row * N + col];
}

// Lecture de Dinv[col*N + col] : col varie dans le warp, donc les adresses sont
// espacees de N+1 flottants. C'est le defaut identifie avant codage et corrige
// par l'organisation B.
__global__ void scale_cols_by_diag(const float* __restrict__ T1,
                                   const float* __restrict__ Dinv,
                                   float* __restrict__ T2,
                                   int N)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= N || col >= N) return;

    T2[row * N + col] = T1[row * N + col] * Dinv[col * N + col];
}

LaunchCfg launch_scale_rows_by_diag(const float* d_Dinv, const float* d_E,
                                    float* d_T1, int N)
{
    const dim3 block(V2_BX, V2_BY);
    const dim3 grid(ceil_div(N, V2_BX), ceil_div(N, V2_BY));
    scale_rows_by_diag<<<grid, block>>>(d_Dinv, d_E, d_T1, N);
    CUDA_CHECK_LAUNCH();
    return { grid, block, 0 };
}

LaunchCfg launch_scale_cols_by_diag(const float* d_T1, const float* d_Dinv,
                                    float* d_T2, int N)
{
    const dim3 block(V2_BX, V2_BY);
    const dim3 grid(ceil_div(N, V2_BX), ceil_div(N, V2_BY));
    scale_cols_by_diag<<<grid, block>>>(d_T1, d_Dinv, d_T2, N);
    CUDA_CHECK_LAUNCH();
    return { grid, block, 0 };
}

// ===========================================================================
// Organisation B : D^-1 est un vecteur de N flottants
// ===========================================================================

// N fils seulement : la diagonale n'a que N valeurs utiles.
// Le noyau d'inversion de V1 ecrivait N*N valeurs dont N*N - N zeros.
__global__ void inverse_diagonal_vector(const float* __restrict__ D,
                                        float* __restrict__ dinv,
                                        int N)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    dinv[i] = 1.0f / D[i * N + i];
}

// dinv[row] : constant pour les fils d'une meme ligne -> diffusion.
__global__ void scale_rows_by_vec(const float* __restrict__ dinv,
                                  const float* __restrict__ E,
                                  float* __restrict__ T1,
                                  int N)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= N || col >= N) return;

    T1[row * N + col] = dinv[row] * E[row * N + col];
}

// dinv[col] : col varie dans le warp -> 16 flottants consecutifs, soit un seul
// segment de 64 octets. Acces coalesce, contrairement a l'organisation A.
// Une copie en memoire partagee n'apporterait rien ici : la lecture est deja
// coalescee et tient dans un seul secteur, et elle couterait une barriere.
__global__ void scale_cols_by_vec(const float* __restrict__ T1,
                                  const float* __restrict__ dinv,
                                  float* __restrict__ T2,
                                  int N)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= N || col >= N) return;

    T2[row * N + col] = T1[row * N + col] * dinv[col];
}

// La soustraction Ainv2 = D^-1 - T2 reconstruit la diagonale a la volee.
// Aucune matrice D^-1 complete n'est jamais materialisee dans cette organisation.
__global__ void ainv2_from_vec(const float* __restrict__ dinv,
                               const float* __restrict__ T2,
                               float* __restrict__ Ainv2,
                               int N)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= N || col >= N) return;

    const float diag = (row == col) ? dinv[row] : 0.0f;
    Ainv2[row * N + col] = diag - T2[row * N + col];
}

LaunchCfg launch_inverse_diagonal_vector(const float* d_D, float* d_dinv, int N)
{
    const dim3 block(256, 1);
    const dim3 grid(ceil_div(N, 256), 1);
    inverse_diagonal_vector<<<grid, block>>>(d_D, d_dinv, N);
    CUDA_CHECK_LAUNCH();
    return { grid, block, 0 };
}

LaunchCfg launch_scale_rows_by_vec(const float* d_dinv, const float* d_E,
                                   float* d_T1, int N)
{
    const dim3 block(V2_BX, V2_BY);
    const dim3 grid(ceil_div(N, V2_BX), ceil_div(N, V2_BY));
    scale_rows_by_vec<<<grid, block>>>(d_dinv, d_E, d_T1, N);
    CUDA_CHECK_LAUNCH();
    return { grid, block, 0 };
}

LaunchCfg launch_scale_cols_by_vec(const float* d_T1, const float* d_dinv,
                                   float* d_T2, int N)
{
    const dim3 block(V2_BX, V2_BY);
    const dim3 grid(ceil_div(N, V2_BX), ceil_div(N, V2_BY));
    scale_cols_by_vec<<<grid, block>>>(d_T1, d_dinv, d_T2, N);
    CUDA_CHECK_LAUNCH();
    return { grid, block, 0 };
}

LaunchCfg launch_ainv2_from_vec(const float* d_dinv, const float* d_T2,
                                float* d_Ainv2, int N)
{
    const dim3 block(V2_BX, V2_BY);
    const dim3 grid(ceil_div(N, V2_BX), ceil_div(N, V2_BY));
    ainv2_from_vec<<<grid, block>>>(d_dinv, d_T2, d_Ainv2, N);
    CUDA_CHECK_LAUNCH();
    return { grid, block, 0 };
}
