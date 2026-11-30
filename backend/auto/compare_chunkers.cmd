:: auto/compare_chunkers.cmd
:: Purpose: Compare RAG budget chunking strategies and transcript topic segmentation
:: Usage: auto\compare_chunkers.cmd [FLAGS] (run from the backend directory)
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

:run_compare_chunkers
:: CHUNKING STRATEGY COMPARISON CLI WRAPPER
:: Entrypoint: uv run python scripts/compare_chunkers.py
::
:: FLAGS EXPLANATION (passed through via %*):
:: --json [PATH] ...............: evaluate HistoricalBudget strategies on JSON (defaults to data/samples/budgets_sample.json)
:: --plain-text [PATH] .........: evaluate TopicSegmentationChunker on plain text (defaults to data/samples/transcript_sample.txt)
:: --strategies ................: 'all' or comma-separated strategy names
:: --queries ...................: 'default', comma-separated queries, or empty
:: --show-stats ................: print corpus health statistics table
:: --show-top-k N ..............: print top-N matches per query
:: --resolve-parents ...........: print parent preview for hierarchical child matches
:: --transcript-thresholds .....: comma-separated thresholds for --plain-text (defaults to 0.45,0.55,0.65)
:: --output PATH ...............: write Markdown comparison report to PATH
:: --help ......................: display CLI usage and exit
::
:: EXAMPLE:
::   auto\compare_chunkers --json --plain-text --strategies all --queries default --show-stats --show-top-k 3 --resolve-parents
uv run python scripts/compare_chunkers.py %* || goto command_failed

echo [SUCCESS] Chunking comparison completed.>&2
echo !DATE! !TIME!>&2
goto end

:command_failed
set "_EXIT_CODE=%ERRORLEVEL%"
echo [ERROR] Chunking comparison failed with exit code %_EXIT_CODE%.>&2

:end
:: Restore the original environment variables and exit with the resulting exit code
endlocal & exit /b %_EXIT_CODE%
