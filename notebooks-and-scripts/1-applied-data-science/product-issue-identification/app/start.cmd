@echo off
setlocal
pushd "%~dp0..\azure" || exit /b 1
docker compose up -d --build --wait --wait-timeout 180
if errorlevel 1 (
  docker compose ps
  echo Check Docker Desktop and the service logs.
  pause
) else (
  start "" "http://127.0.0.1:8502"
)
popd
