@echo off
set CUDA_PATH=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.0
cd /d D:\tools\src\basalt-upstream
cmake --workflow --preset release > build.log 2>&1
