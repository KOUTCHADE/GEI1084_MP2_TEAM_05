@echo off
rem GEI1084 MP2 - Campagne V4 complete sur le poste du labo (RTX 2080 Ti, sm_75).
rem A lancer depuis une invite "x64 Native Tools" de Visual Studio, dans 02_CUDA\V4\src.
rem Prerequis : 02_CUDA\V4\data\ rempli par 05_Reproducibility\MATLAB\mp2_generate_v4.m
setlocal
pushd "%~dp0" || exit /b 1
set "IDSRC=..\..\..\05_Reproducibility\MP2_identity.txt"
set "DATA=..\data"
set "OUT=..\out_labo"
if not exist "%DATA%\meta.txt" ( echo Donnees absentes : lancer mp2_generate_v4.m dans MATLAB. & goto :fin )
if not exist "%OUT%" mkdir "%OUT%"
if not exist "%OUT%\san" mkdir "%OUT%\san"
rem Seules les lignes qui commencent par MP2_TOKEN / SEED (le fichier contient aussi un exemple de test).
findstr /b "MP2_TOKEN SEED" "%IDSRC%" > "%OUT%\mp2_id.txt"
set "ID=%OUT%\mp2_id.txt"
type "%ID%"

echo === 1. Compilation sm_75
call compile_v4.bat sm_75 || ( echo Echec de compilation & goto :fin )

echo === 2. GPU
mp2.exe --mode query > "%OUT%\gpu_query.txt" 2>&1
type "%OUT%\gpu_query.txt"

echo === 3. Validation V1-V4 contre MATLAB
mp2.exe --mode validate --data "%DATA%" --out "%OUT%" --id "%ID%" > "%OUT%\validate_log.txt" 2>&1
type "%OUT%\validate_log.txt"

echo === 4. Temps V1-V3 sur ce GPU (20 warm-up, 200 rep.)
mp2.exe --mode time --data "%DATA%" --out "%OUT%" --id "%ID%" --warm 20 --reps 200 > "%OUT%\time_log.txt" 2>&1

echo === 5. Debit V4 : JOB/CHUNK, S = 1, 2, 4, B = 128 (20 warm-up, 200 rep.)
mp2.exe --mode v4 --data "%DATA%" --out "%OUT%" --id "%ID%" --warm 20 --reps 200 > "%OUT%\v4_log.txt" 2>&1
type "%OUT%\v4_log.txt"

echo === 6. Balayage de B
mp2.exe --mode v4sweep --data "%DATA%" --out "%OUT%" --id "%ID%" > "%OUT%\v4_sweep_log.txt" 2>&1

echo === 7. Compute Sanitizer (4 outils, 1 repetition)
for %%T in (memcheck initcheck synccheck) do (
  call compute-sanitizer --tool %%T mp2.exe --mode v4 --data "%DATA%" --out "%OUT%\san" --id "%ID%" --warm 0 --reps 1 > "%OUT%\%%T_V4.txt" 2>&1
)

rem racecheck sur un seul lancement du lot (en mode JOB, trop de lancements concurrents pour l'outil)
call compute-sanitizer --tool racecheck --racecheck-report all mp2.exe --mode profile --version v4 --data "%DATA%" --out "%OUT%" --id "%ID%" > "%OUT%\racecheck_V4_lot.txt" 2>&1

echo === 8. Nsight Compute (sections compatibles 2020.3)
call ncu --section SpeedOfLight --section Occupancy --section LaunchStats -f -o "%OUT%\v4_profile_labo" mp2.exe --mode profile --version v4 --data "%DATA%" --out "%OUT%" --id "%ID%" > "%OUT%\ncu_v4_log.txt" 2>&1
call ncu --import "%OUT%\v4_profile_labo.ncu-rep" --csv --page details > "%OUT%\v4_ncu_details.csv" 2>&1

echo === Termine : resultats dans %OUT%
:fin
popd
endlocal
