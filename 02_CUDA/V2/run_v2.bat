@echo off
REM GEI1084 - Mini-projet 2 - V2 : production des preuves

set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2
set PATH=%CUDA_PATH%\bin;%CUDA_PATH%\libnvvp;%PATH%

if not exist v2.exe ( echo [ERREUR] v2.exe introuvable, lancez build_v2.bat & exit /b 1 )
if not exist ref\A.bin ( echo [ERREUR] dossier ref introuvable & exit /b 1 )

echo === 1/3 Validation et chronometrage ===
v2.exe > v2_console.txt 2>&1
type v2_console.txt

echo.
echo === 2/3 Compute Sanitizer (mode validate) ===
REM Le mode "validate" n'execute chaque chaine qu'une fois, soit 12 noyaux.
REM Instrumenter la phase de mesure (environ 67 000 lancements) prendrait des
REM heures sans apporter la moindre information de correction supplementaire.
call compute-sanitizer --tool memcheck  v2.exe validate > v2_memcheck.txt  2>&1
echo   memcheck  : termine
call compute-sanitizer --tool racecheck v2.exe validate > v2_racecheck.txt 2>&1
echo   racecheck : termine
call compute-sanitizer --tool synccheck v2.exe validate > v2_synccheck.txt 2>&1
echo   synccheck : termine
echo.
findstr /C:"ERROR SUMMARY" /C:"RACECHECK SUMMARY" v2_memcheck.txt v2_racecheck.txt v2_synccheck.txt

echo.
echo === 3/3 Nsight Compute (mode validate) ===
ncu --set full -o v2_profile --target-processes all v2.exe validate
echo.
echo Termine. Fichiers produits :
echo   v2_validation.csv  v2_timing.csv  v2_timing_summary.csv
echo   v2_console.txt  v2_memcheck.txt  v2_racecheck.txt  v2_synccheck.txt
echo   v2_profile.ncu-rep  Ainv2_V2.bin  Ainv2_V2.hdr
