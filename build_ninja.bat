@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin;%PATH%"
cd /d D:\tools\src\basalt-upstream
if not exist build\CMakeCache.txt (
  cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -B build -S . || exit /b 1
)
cmake --build build --parallel 4
