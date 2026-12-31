@echo off
rem kindi: run the Kindi command line from this source tree without installing it.
rem Put this folder (bin) on PATH, or copy this file next to your other commands and set KINDI_SRC to the
rem source folder. Example: kindi launch copilot --model bonsai2-27b   (or: kindi launch claude --model bonsai2-27b)
setlocal
if not defined KINDI_SRC set "KINDI_SRC=%~dp0.."
rem -I isolates Python from the current directory; sys.path[0] = KINDI_SRC (read from the environment, so spaces,
rem trailing backslashes and & in the path stay safe); %* stays outside parentheses so ( or ) in an argument is not split.
where py >nul 2>nul
if errorlevel 1 goto python
py -3 -I -c "import os,runpy,sys; sys.path.insert(0, os.environ['KINDI_SRC']); runpy.run_module('kindi', run_name='__main__', alter_sys=True)" %*
exit /b %errorlevel%
:python
python -I -c "import os,runpy,sys; sys.path.insert(0, os.environ['KINDI_SRC']); runpy.run_module('kindi', run_name='__main__', alter_sys=True)" %*
exit /b %errorlevel%
