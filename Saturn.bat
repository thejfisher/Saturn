@echo off
pushd "%~dp0"
python saturn_app.py
if errorlevel 1 pause
popd
