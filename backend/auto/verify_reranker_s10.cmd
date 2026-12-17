:: auto/verify_reranker_s10.cmd
:: Purpose: Verify local cross-encoder reranker model loading and sanity-pair ranking
:: Usage: auto\verify_reranker_s10
::        auto\verify_reranker_s10.cmd
@echo off

:: setlocal preserves the original environment variables; endlocal restores them before exit
:: Enable `delayed expansion` to handle environment variables correctly within blocks
setlocal ENABLEDELAYEDEXPANSION
set "_EXIT_CODE=0"
echo !DATE! !TIME!>&2

:: Require invocation from this repository's backend directory.
for %%I in ("%~dp0..") do set "PROJECT_ROOT=%%~fI"
for %%I in ("%CD%") do set "CURRENT_DIR=%%~fI"
if /i not "!CURRENT_DIR!"=="!PROJECT_ROOT!" (
    echo Error: Run this script from the backend directory: "!PROJECT_ROOT!">&2
    set "_EXIT_CODE=1"
    goto end
)

:: CROSS-ENCODER RERANKER PRE-FLIGHT CLI WRAPPER
uv run python scripts/verify_reranker_s10.py || goto command_failed

echo [SUCCESS] Cross-encoder reranker verification completed.>&2
echo !DATE! !TIME!>&2
goto end

:command_failed
set "_EXIT_CODE=%ERRORLEVEL%"
echo [ERROR] Cross-encoder reranker verification failed with exit code %_EXIT_CODE%.>&2

:end
:: Restore the original environment variables and exit with the resulting exit code
endlocal & exit /b %_EXIT_CODE%
