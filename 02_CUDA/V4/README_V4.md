# V4 – traitement d'un lot de B instances indépendantes (plusieurs canaux)

Instance r = estimation de canal H⁽ʳ⁾ (256×32) d'une observation pilote → A⁻¹₍₂₎⁽ʳ⁾ (32×32). B = 128 (`Hbatch.f32`, généré par `mp2_generate.m` avec `rng(SEED+1)`, H⁽¹⁾ = canal de la réalisation figée).

Noyau : V3-F2 inchangé (`launch_v3_fused` avec décalage de pointeur). Fonction : `v4_run_once()` dans `src/v4_batch.cu`.

## Ordonnancements (mêmes 128 instances)

| Granularité | S = 1 | S = 2 | S = 4 |
|---|---|---|---|
| JOB : instance r → stream (r−1) mod S ; H2D, noyau 1 bloc, D2H | 128 instances sur s0 | 64 + 64 | 32 × 4 |
| CHUNK : bloc contigu de B/S instances ; 1 H2D, 1 noyau B/S blocs, 1 D2H par stream | 1 × 128 | 2 × 64 | 4 × 32 |

## Dépendances et synchronisation

- Dans une instance : ordre du stream (copie → noyau → copie), sans événement.
- `cudaEventRecord(start, s0)` puis `cudaStreamWaitEvent(s_k, start)` : départ commun.
- `cudaEventRecord(join_k, s_k)` puis `cudaStreamWaitEvent(s0, join_k)` : jonction, puis `stop` ; une seule `cudaEventSynchronize(stop)` côté hôte.
- Mémoire hôte verrouillée (`cudaMallocHost`), streams `cudaStreamNonBlocking`, sentinelle NaN avant chaque essai validé.

## Résultats (RTX 4060 Laptop, 50 lots)

JOB 4,32 / 2,63 / 2,14 ms ; CHUNK 0,661 / 0,694 / 0,807 ms pour S = 1 / 2 / 4. Recommandation : CHUNK, 1 stream (193 700 instances/s).
