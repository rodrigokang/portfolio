@echo off
setlocal
pushd "%~dp0..\azure" || exit /b 1
docker compose down
if errorlevel 1 pause
popd
