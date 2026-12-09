// GEI1084 - Laboratoire 6 : noyau tuilé généralisé (mémoire partagée), T ∈ {2,4,8,16}.
#include "cuda_helpers.h"

// Bloc = (TILE, TILE) : un fil par élément de la tuile de sortie.
// Ressources par bloc : TILE^2 fils, 2*TILE^2*sizeof(float) octets partagés,
// P = ceil(N / TILE) phases.
template <int TILE>
__global__ void mm_tiled(const float* __restrict__ A,
                         const float* __restrict__ B,
                         float* __restrict__ C, int N)
{
    __shared__ float As[TILE][TILE];  // tuile de A : lignes du bloc, colonnes de la phase
    __shared__ float Bs[TILE][TILE];  // tuile de B : lignes de la phase, colonnes du bloc

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;  // ligne de C produite par ce fil
    const int col = blockIdx.x * TILE + tx;  // colonne de C produite par ce fil
    const int phases = (N + TILE - 1) / TILE;

    float sum = 0.0f;
    for (int p = 0; p < phases; ++p) {
        // Chargements coopératifs : chaque fil charge 1 élément de A et 1 de B.
        // tx varie le plus vite -> adresses globales consécutives (coalescées).
        const int aCol = p * TILE + tx;
        const int bRow = p * TILE + ty;
        As[ty][tx] = (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;  // zéro hors bornes
        Bs[ty][tx] = (bRow < N && col < N) ? B[bRow * N + col] : 0.0f;

        // Barrière 1 (lecture après écriture) : les tuiles doivent être complètes
        // avant que quiconque ne les lise.
        __syncthreads();

#pragma unroll
        for (int k = 0; k < TILE; ++k)
            sum += As[ty][k] * Bs[k][tx];

        // Barrière 2 (écriture après lecture) : personne ne doit écraser As/Bs
        // à la phase p+1 tant qu'un fil lit encore les tuiles de la phase p.
        __syncthreads();
    }

    if (row < N && col < N) C[row * N + col] = sum;
}

template <int TILE>
static LaunchCfg launch_tiled_t(const float* dA, const float* dB, float* dC, int N)
{
    const dim3 block(TILE, TILE);
    const dim3 grid(ceil_div(N, TILE), ceil_div(N, TILE));
    mm_tiled<TILE><<<grid, block>>>(dA, dB, dC, N);
    CUDA_CHECK_LAUNCH();
    return {grid, block, 2u * TILE * TILE * sizeof(float)};
}

bool launch_tiled(int tile, const float* dA, const float* dB, float* dC, int N, LaunchCfg* cfg)
{
    LaunchCfg c{};
    switch (tile) {
        case 2:  c = launch_tiled_t<2>(dA, dB, dC, N);  break;
        case 4:  c = launch_tiled_t<4>(dA, dB, dC, N);  break;
        case 8:  c = launch_tiled_t<8>(dA, dB, dC, N);  break;
        case 16: c = launch_tiled_t<16>(dA, dB, dC, N); break;
        default: return false;
    }
    if (cfg) *cfg = c;
    return true;
}
