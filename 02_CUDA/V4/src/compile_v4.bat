@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "V4_ARCH=%~1"
if not defined V4_ARCH set "V4_ARCH=sm_89"

where nvcc >nul 2>&1 || (
  echo nvcc introuvable. Ajouter le dossier bin de CUDA au PATH.
  popd
  exit /b 1
)
where cl >nul 2>&1 || (
  echo cl introuvable. Ouvrir une invite x64 Native Tools de Visual Studio.
  popd
  exit /b 1
)

nvcc -O2 -lineinfo "-arch=%V4_ARCH%" -I "..\common" ^
  "mp2_main.cpp" "v1_generic.cu" "v1_team.cu" ^
  "v2_diagonal.cu" "v3_fused.cu" ^
  "v4_batch.cpp" -o "mp2.exe"
set "V4_EXIT=%ERRORLEVEL%"
popd
exit /b %V4_EXIT%
