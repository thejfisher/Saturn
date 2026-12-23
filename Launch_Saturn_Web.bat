@echo off
pushd "%~dp0web"
echo Starting Saturn Web Server on http://localhost:8000 (WebGPU unlocked)...
start "Saturn Web Server (Keep Open)" cmd /k "python -m http.server 8000"
timeout /t 2 /nobreak >nul
start "" "http://localhost:8000"
popd
