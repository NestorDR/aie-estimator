:: auto/eval_reranking_s10.cmd
:: Purpose: Run the 4-configuration A/B/C/D retrieval and cross-encoder reranking benchmark
:: Usage: auto\eval_reranking_s10 [--runs 3] [--k 5] [--distance-threshold 0.6] [--output-markdown report.md] [--output-json report.json]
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

:: RETRIEVAL & RERANKING BENCHMARK CLI WRAPPER
:: Entrypoint: uv run python scripts/eval_reranking_s10.py
::
:: FLAGS EXPLANATION (passed through via %*):
:: --golden-set ............: Path to golden retrieval JSON file
:: --runs ..................: Measured warm runs per (config, query) pair (default: 3)
:: --k .....................: Top-k results per query (default: 5)
:: --distance-threshold ....: Optional cosine-distance cutoff override
:: --max-chunks-per-budget .: Optional per-budget chunk cap override
:: --output-markdown .......: Optional UTF-8 file path to write the Markdown report
:: --output-json ...........: Optional UTF-8 file path to write the raw JSON report
:: --help ..................: Display CLI usage and exit
uv run python scripts/eval_reranking_s10.py %* || goto command_failed

echo [SUCCESS] Retrieval and reranking benchmark completed.>&2
echo !DATE! !TIME!>&2
goto end

:command_failed
set "_EXIT_CODE=%ERRORLEVEL%"
echo [ERROR] Retrieval and reranking benchmark failed with exit code %_EXIT_CODE%.>&2

:end
:: Restore the original environment variables and exit with the resulting exit code
endlocal & exit /b %_EXIT_CODE%
