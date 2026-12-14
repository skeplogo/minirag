@echo off
rem ===========================================================================
rem  minirag runner  --  run this file.
rem
rem  ASCII only on purpose: cmd.exe reads .cmd files in the OEM code page,
rem  so non-ASCII text in here would be mangled into bogus commands.
rem ===========================================================================
rem
rem  Usage:
rem      run.cmd                                  run the evaluation (default)
rem      run.cmd --ask "what is RAG"              ask a question
rem      run.cmd --eval                           run the evaluation
rem      run.cmd --compare-versions "question"    diff answers across doc versions
rem      run.cmd selftest                         run all 3 module self-tests
rem      run.cmd --strategy paragraph --size 400 --ask "..."
rem      run.cmd help                             show this help
rem
rem  Why this file exists:
rem    1. The console code page on Chinese Windows is 936 (GBK) while Python
rem       prints UTF-8, so Chinese output shows up as garbage. This script runs
rem       "chcp 65001" first to switch this console window to UTF-8.
rem    2. It checks that python is installed and prints a clear message if not.
rem    3. Double-clicking it works: with no arguments it runs the evaluation
rem       and then waits for a key press so the window does not vanish.
rem
setlocal
cd /d "%~dp0"

rem Switch this console window to UTF-8 so Chinese text is readable
chcp 65001 >nul
set PYTHONIOENCODING=utf-8

where python >nul 2>nul
if errorlevel 1 goto nopython

if "%~1"=="" goto default
if /i "%~1"=="selftest" goto selftest
if /i "%~1"=="help" goto help
if /i "%~1"=="-h" goto help
if /i "%~1"=="--help" goto help

python src\main.py %*
set RC=%ERRORLEVEL%
goto done

:default
python src\main.py --eval
set RC=%ERRORLEVEL%
goto done

:selftest
echo ================ chunking.py ================
python src\chunking.py
echo.
echo ================ retrieval.py ================
python src\retrieval.py
echo.
echo ================ answering.py ================
python src\answering.py
set RC=0
goto done

:help
echo.
echo   run.cmd                                    run the evaluation (default)
echo   run.cmd --ask "your question"              ask a question
echo   run.cmd --eval                             run the evaluation
echo   run.cmd --compare-versions "question"      diff answers across doc versions
echo   run.cmd selftest                           run 3 module self-tests
echo   run.cmd --strategy paragraph --size 400 --ask "..."    with options
echo.
echo   Anything else is passed straight to src\main.py
echo.
echo   With no arguments, the window waits for a key press at the end.
echo.
set RC=0
goto done

:nopython
echo.
echo [ERROR] python was not found on PATH.
echo.
echo   Install Python 3 from  https://www.python.org/downloads/
echo   and TICK the box "Add python.exe to PATH" during installation.
echo.
echo   To check: open a NEW terminal and type   python --version
echo.
set RC=1
goto done

:done
echo.
if "%~1"=="" (
  echo Press any key to close this window...
  pause >nul
)
exit /b %RC%
