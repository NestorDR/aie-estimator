:: auto/eval_hybrid_search.cmd
:: Purpose: Compare vector vs. hybrid search side-by-side against POST /api/v1/search
:: Usage: auto\eval_hybrid_search [--k 5] [--base-url http://127.0.0.1:8000] [--output hybrid_eval.txt]
::        auto\eval_hybrid_search.cmd --k 5 --output hybrid_eval_s08.txt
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

:run_eval_hybrid_search
:: HYBRID SEARCH EVALUATION CLI WRAPPER
:: Entrypoint: uv run python scripts/eval_hybrid_search.py
::
:: FLAGS EXPLANATION (passed through via %*):
:: --base-url ............: FastAPI backend base URL (default: http://127.0.0.1:8000)
:: --k ...................: Top-k results per mode (1..50, default: 5)
:: --output ..............: Optional UTF-8 file path to save the formatted comparison report
:: --help ................: Display CLI usage and exit
::
:: EXAMPLE:
::   auto\eval_hybrid_search --k 5
uv run python scripts/eval_hybrid_search.py %* || goto command_failed

echo [SUCCESS] Hybrid search evaluation completed.>&2
echo !DATE! !TIME!>&2
goto end

:command_failed
set "_EXIT_CODE=%ERRORLEVEL%"
echo [ERROR] Hybrid search evaluation failed with exit code %_EXIT_CODE%.>&2

:end
:: Restore the original environment variables and exit with the resulting exit code
endlocal & exit /b %_EXIT_CODE%
