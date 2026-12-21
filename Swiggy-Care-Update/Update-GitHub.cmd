@echo off
setlocal
title Swiggy Care Copilot - main branch update
echo This updates umangsingh0907-ui/swiggy-care-copilot on GitHub.
echo It changes 10 files and removes 6 misplaced copies. Models are untouched.
where git >nul 2>nul
if errorlevel 1 (
  echo Install Git for Windows and run this again.
  pause
  exit /b 1
)
if not exist "%~dp0fixes.patch" (
  echo Extract the entire ZIP before running this file.
  pause
  exit /b 1
)
set "work=%TEMP%\SwiggyCare-%RANDOM%-%RANDOM%"
git clone --quiet --single-branch --branch main -c core.autocrlf=false https://github.com/umangsingh0907-ui/swiggy-care-copilot.git "%work%" || goto fail
cd /d "%work%" || goto fail
for /f %%H in ('git rev-parse HEAD') do set "base=%%H"
if not "%base%"=="4aefe9649da61d11d8fa1f7a946665171df5c428" (
  echo The main branch changed since the review. No update attempted.
  pause
  exit /b 1
)
git apply --check --index "%~dp0fixes.patch" || goto fail
git apply --index "%~dp0fixes.patch" || goto fail
git diff --cached --name-status
git diff --cached --check || goto fail
choice /C YN /M "Commit and push these changes to main"
if errorlevel 2 exit /b 0
git commit -m "Fix Parts B to E reports and agent routing, restore tests and remove duplicate uploads" || goto fail
git push origin HEAD:main || goto fail
for /f %%H in ('git rev-parse HEAD') do set "wanted=%%H"
for /f %%H in ('git ls-remote origin refs/heads/main') do set "actual=%%H"
if not "%wanted%"=="%actual%" goto fail
echo SUCCESS - GitHub main verified at %actual%
pause
exit /b 0
:fail
echo Update could not be verified. Check the Git message above.
echo Working copy: %work%
pause
exit /b 1
