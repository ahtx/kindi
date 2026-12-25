@echo off
rem kindi: run the Kindi command line from this source tree without installing it.
rem Put this folder (bin) on PATH, or copy this file next to your other commands and set KINDI_SRC to the
rem source folder. Example: kindi launch copilot --model bonsai2-27b   (or: kindi launch claude --model bonsai2-27b)
setlocal
if not defined KINDI_SRC for %%I in ("%~dp0..") do set "KINDI_SRC=%%~fI"
set "PYTHONPATH=%KINDI_SRC%;%PYTHONPATH%"
where py >nul 2>nul
if not errorlevel 1 (
  py -3 -m kindi %*
) else (
  python -m kindi %*
)
exit /b %errorlevel%
