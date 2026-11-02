@echo off
setlocal EnableExtensions DisableDelayedExpansion

rem Commit local changes and push the current branch to the configured origin.
set "GIT_SYNC_SOURCE=%~dp0"
set "GIT_SYNC_RESULT=0"
set "GIT_SYNC_DRY_RUN="
set "GIT_SYNC_NO_PAUSE=1"
set "GIT_SYNC_PUSHED_DIR="
set "GIT_SYNC_BRANCH="

:parse_args
if "%~1"=="" goto args_done
if /I "%~1"=="/dry-run" (
    set "GIT_SYNC_DRY_RUN=1"
    shift
    goto parse_args
)
if /I "%~1"=="/no-pause" (
    set "GIT_SYNC_NO_PAUSE=1"
    shift
    goto parse_args
)
echo [ERROR] Usage: push.bat [/dry-run] [/no-pause]
set "GIT_SYNC_RESULT=1"
goto finish

:args_done
where git >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Git is not installed or is not on PATH.
    set "GIT_SYNC_RESULT=1"
    goto finish
)
pushd "%GIT_SYNC_SOURCE%"
if errorlevel 1 (
    echo [ERROR] Cannot open the project folder.
    set "GIT_SYNC_RESULT=1"
    goto finish
)
set "GIT_SYNC_PUSHED_DIR=1"
git rev-parse --is-inside-work-tree >nul 2>&1
if errorlevel 1 (
    echo [ERROR] This folder is not a Git working tree.
    set "GIT_SYNC_RESULT=1"
    goto finish
)
git remote get-url origin >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Git remote 'origin' is not configured.
    set "GIT_SYNC_RESULT=1"
    goto finish
)
for /f "delims=" %%B in ('git symbolic-ref --quiet --short HEAD') do set "GIT_SYNC_BRANCH=%%B"
if not defined GIT_SYNC_BRANCH (
    echo [ERROR] Detached HEAD. Check out a branch before pushing.
    set "GIT_SYNC_RESULT=1"
    goto finish
)

echo Branch: "%GIT_SYNC_BRANCH%"
echo Remote:
git remote get-url origin
echo.
if defined GIT_SYNC_DRY_RUN goto preview

echo [1/3] Stage changes, respecting .gitignore
git add --all
if errorlevel 1 goto git_failed

git diff --cached --quiet --exit-code
if errorlevel 2 goto git_failed
if errorlevel 1 goto commit_changes
echo [2/3] No new changes to commit.
goto push_changes

:commit_changes
echo [2/3] Commit changes
git commit -m "Update mesh_gen"
if errorlevel 1 goto git_failed

:push_changes
echo [3/3] Push to GitHub
git push --set-upstream origin "%GIT_SYNC_BRANCH%"
if errorlevel 1 goto git_failed
echo.
echo [OK] Git push completed.
echo On the server: git pull --ff-only
goto finish

:preview
echo PREVIEW ONLY: no staging, commit, or network push.
git status --short
if errorlevel 1 goto git_failed
echo.
echo Planned: git add --all
echo Planned: git commit -m "Update mesh_gen" when changes exist
echo Planned: git push --set-upstream origin "%GIT_SYNC_BRANCH%"
goto finish

:git_failed
echo.
echo [ERROR] Git command failed. Check the output above.
echo Local commits are kept if the push failed. Fix the error and run again.
set "GIT_SYNC_RESULT=1"

:finish
if defined GIT_SYNC_PUSHED_DIR popd
if not defined GIT_SYNC_NO_PAUSE pause
exit /b %GIT_SYNC_RESULT%
