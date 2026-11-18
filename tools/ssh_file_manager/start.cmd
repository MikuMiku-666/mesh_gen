@echo off
setlocal
cd /d "%~dp0"
where node >nul 2>nul
if errorlevel 1 (
  echo Please install Node.js 22 or newer, then reopen this file.
  pause
  exit /b 1
)
if not exist "node_modules\ssh2\package.json" (
  call npm ci --omit=optional --no-audit --no-fund
  if errorlevel 1 (
    pause
    exit /b 1
  )
)
echo Open http://127.0.0.1:4177 in your browser.
echo Keep this window open. Press Ctrl+C to stop.
node server.mjs
pause
