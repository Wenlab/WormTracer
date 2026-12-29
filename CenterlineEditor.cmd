@echo off
setlocal
cd /d "%~dp0"
if exist ".pixi\envs\default\python.exe" (
    ".pixi\envs\default\python.exe" -X utf8 -m offline.editor --open %*
) else (
    pixi run --as-is python -X utf8 -m offline.editor --open %*
)
if errorlevel 1 pause
