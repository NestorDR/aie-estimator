:: auto/query_examples.cmd
:: Purpose: Run the 5 representative semantic search queries against POST /api/v1/search
:: Usage: auto\query_examples [--ingest] [--k 5] [--base-url http://127.0.0.1:8000] [--output output_examples_s08.txt]
::        auto\query_examples.cmd --ingest --output output_examples_s08.txt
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

:run_query_examples
:: SEMANTIC SEARCH VERIFICATION CLI WRAPPER
:: Entrypoint: uv run python scripts/query_examples.py
::
:: FLAGS EXPLANATION (passed through via %*):
:: --base-url ............: FastAPI backend base URL (default: http://127.0.0.1:8000)
:: --k ...................: Top-k results per query (1..50, default: 5)
:: --max-chars ...........: Max chars per result content line (0 = full content, default: 0)
:: --ingest ..............: Idempotently seed sample budgets before searching
:: --budgets-path ........: Sample budgets JSON path used with --ingest
:: --output ..............: Optional UTF-8 file path to save the formatted report
:: --help ................: Display CLI usage and exit
::
:: EXAMPLE:
::   auto\query_examples --ingest --output output_examples_s08.txt
uv run python scripts/query_examples.py %* || goto command_failed

echo [SUCCESS] Semantic search examples completed.>&2
echo !DATE! !TIME!>&2
goto end

:command_failed
set "_EXIT_CODE=%ERRORLEVEL%"
echo [ERROR] Semantic search examples failed with exit code %_EXIT_CODE%.>&2

:end
:: Restore the original environment variables and exit with the resulting exit code
endlocal & exit /b %_EXIT_CODE%
