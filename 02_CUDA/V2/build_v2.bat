@echo off
REM GEI1084 - Mini-projet 2 - V2 : construction
REM A lancer depuis "x64 Native Tools Command Prompt for VS 2019"

set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2
set PATH=%CUDA_PATH%\bin;%CUDA_PATH%\libnvvp;%PATH%

echo === Version de nvcc ===
nvcc --version | findstr /C:"release"
echo.

set SRC=host_main_v2.cpp NSE_V2_Scaling.cu NSE_InverseDiagonale.cu NSE_Subtract.cu MM_K1_Element.cu

echo === Binaire de mesure et de validation ===
nvcc -O2 -std=c++14 -arch=sm_75 -lineinfo -o v2.exe %SRC%
if errorlevel 1 ( echo [ECHEC] compilation optimisee & exit /b 1 )

echo === Binaire de debogage GPU ===
nvcc -G -g -std=c++14 -arch=sm_75 -o v2_dbg.exe %SRC%
if errorlevel 1 ( echo [ECHEC] compilation debogage & exit /b 1 )

echo.
echo Construction terminee : v2.exe et v2_dbg.exe
