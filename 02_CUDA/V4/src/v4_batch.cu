// GEI1084 MP2 - V4 : traitement d'un lot de B instances independantes H(r) (plusieurs canaux).
// Chaque instance r suit exactement l'algorithme V3 (noyau fusionne F2, 1 bloc = 1 instance) :
//   H2D de H(r) (256x32 float, 32 Ko) -> noyau -> D2H de A^-1_(2)(r) (32x32 float, 4 Ko).
// Dependances : a l'interieur d'une instance, l'ordre d'un meme stream suffit (copie -> noyau -> copie).
// Entre instances : aucune dependance. Evenements seulement pour (1) le depart commun du chronometre,
// (2) la jonction des streams avant l'evenement d'arret. Aucune synchronisation globale dans la boucle.
// Deux granularites d'ordonnancement, pour les MEMES B instances :
//   JOB   : instance r -> stream r mod S, 3 commandes par instance (3B commandes au total) ;
//   CHUNK : bloc contigu de B/S instances par stream, 3 commandes par stream (copie, noyau a B/S blocs, copie).
#include "mp2_kernels.h"
#include "mp2_common.h"
#include "v4_batch.h"

float v4_run_once(const float* hH, float* hOut, float* dH, float* dOut, int B, int S, bool chunk,
                  cudaStream_t* st, cudaEvent_t start, cudaEvent_t stop, cudaEvent_t* joinEv) {
    const size_t hElems = (size_t)NBS * KU, oElems = (size_t)KU * KU;
    CUDA_CHECK(cudaEventRecord(start, st[0]));
    for (int s = 1; s < S; ++s) CUDA_CHECK(cudaStreamWaitEvent(st[s], start, 0));   // depart commun
    if (chunk) {
        for (int s = 0; s < S; ++s) {
            const int b0 = (int)((long long)B * s / S), b1 = (int)((long long)B * (s + 1) / S), n = b1 - b0;
            if (n <= 0) continue;
            CUDA_CHECK(cudaMemcpyAsync(dH + b0 * hElems, hH + b0 * hElems, n * hElems * sizeof(float), cudaMemcpyHostToDevice, st[s]));
            launch_v3_fused(dH + b0 * hElems, dOut + b0 * oElems, n, st[s]);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpyAsync(hOut + b0 * oElems, dOut + b0 * oElems, n * oElems * sizeof(float), cudaMemcpyDeviceToHost, st[s]));
        }
    } else {
        for (int r = 0; r < B; ++r) {
            cudaStream_t s = st[r % S];
            CUDA_CHECK(cudaMemcpyAsync(dH + r * hElems, hH + r * hElems, hElems * sizeof(float), cudaMemcpyHostToDevice, s));
            launch_v3_fused(dH + r * hElems, dOut + r * oElems, 1, s);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpyAsync(hOut + r * oElems, dOut + r * oElems, oElems * sizeof(float), cudaMemcpyDeviceToHost, s));
        }
    }
    for (int s = 1; s < S; ++s) {                                   // jonction : stream 0 attend les autres
        CUDA_CHECK(cudaEventRecord(joinEv[s], st[s]));
        CUDA_CHECK(cudaStreamWaitEvent(st[0], joinEv[s], 0));
    }
    CUDA_CHECK(cudaEventRecord(stop, st[0]));
    CUDA_CHECK(cudaEventSynchronize(stop));                          // seule attente hote, en fin de lot
    float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    return ms;
}
