#pragma once
// GEI1084 - utilitaires CUDA communs (verification d'erreurs, division plafond,
// configuration de lancement, declarations des lanceurs). Repris du Laboratoire 6.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

// Verifie le code de retour de tout appel de l'API runtime CUDA.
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

// A appeler immediatement apres un lancement <<<...>>> : erreurs de configuration.
#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

// Plafond entier : nombre de blocs/phases necessaires pour couvrir n elements.
inline unsigned int ceil_div(unsigned int n, unsigned int d) { return (n + d - 1u) / d; }

// Geometrie effectivement utilisee par un lanceur (journalisee dans les CSV).
struct LaunchCfg {
    dim3 grid;
    dim3 block;
    size_t shared_bytes;  // memoire partagee statique par bloc
};

// ---- Lanceurs (definis dans les fichiers .cu) ----
LaunchCfg launch_k1_element(const float* dA, const float* dB, float* dC, int N);
