@echo off
rem kindi: run the Kindi command line from this source tree without installing it.
rem Put this folder (bin) on PATH, or copy this file next to your other commands and set KINDI_SRC to the
rem source folder. Example: kindi launch claude --model bonsai2-27b
setlocal
if not defined KINDI_SRC for %%I in ("%~dp0..") do set "KINDI_SRC=%%~fI"
rem sys.path[0] = KINDI_SRC, so a kindi package in the current directory cannot replace this source tree;
rem %* is kept outside parentheses so an argument containing ( or ) is not split.
where py >nul 2>nul
if errorlevel 1 goto python
py -3 -c "import runpy,sys; sys.path.insert(0, sys.argv.pop(1)); runpy.run_module('kindi', run_name='__main__', alter_sys=True)" "%KINDI_SRC%" %*
exit /b %errorlevel%
:python
python -c "import runpy,sys; sys.path.insert(0, sys.argv.pop(1)); runpy.run_module('kindi', run_name='__main__', alter_sys=True)" "%KINDI_SRC%" %*
exit /b %errorlevel%
