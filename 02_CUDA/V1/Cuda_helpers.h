#pragma once
// GEI1084 - Laboratoire 6 : utilitaires CUDA communs (vérification d'erreurs,
// division plafond, configuration de lancement, déclarations des lanceurs).
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

// Vérifie le code de retour de tout appel de l'API runtime CUDA.
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            std::fprintf(stderr, "Erreur CUDA %s (%d) a %s:%d : %s\n",          \
                         cudaGetErrorName(err_), static_cast<int>(err_),        \
                         __FILE__, __LINE__, cudaGetErrorString(err_));         \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)

// À appeler immédiatement après un lancement <<<...>>> : erreurs de configuration.
#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

// Plafond entier : nombre de blocs/phases nécessaires pour couvrir n éléments.
inline unsigned int ceil_div(unsigned int n, unsigned int d) { return (n + d - 1u) / d; }

// Géométrie effectivement utilisée par un lanceur (journalisée dans les CSV).
struct LaunchCfg {
    dim3 grid;
    dim3 block;
    size_t shared_bytes;  // mémoire partagée statique par bloc (0 pour K1/K2/K3)
};

// ---- Lanceurs (définis dans les fichiers .cu) ----
// Chaque lanceur calcule la grille par plafond, lance le noyau et vérifie
// cudaGetLastError(). Les pointeurs sont des pointeurs device.
LaunchCfg launch_k1_element(const float* dA, const float* dB, float* dC, int N);
LaunchCfg launch_k2_row(const float* dA, const float* dB, float* dC, int N);
LaunchCfg launch_k3_column(const float* dA, const float* dB, float* dC, int N);
// tile ∈ {2, 4, 8, 16}; retourne false si la taille n'est pas supportée.
bool launch_tiled(int tile, const float* dA, const float* dB, float* dC, int N, LaunchCfg* cfg);
// Noyau fautif fourni (T = 8), conservé pour l'investigation E.
LaunchCfg launch_tiled_sync_faulty8(const float* dA, const float* dB, float* dC, int N);
