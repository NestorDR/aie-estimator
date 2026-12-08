:: auto/trace_transcript.cmd
:: Purpose: Run live RAG trace (Step 1 embedding + Step 2 vector/hybrid search) on a raw transcript
:: Usage: auto\trace_transcript [--transcript ..\examples\transcripts\02_ambiguous.txt] [--k 5] [--base-url http://127.0.0.1:8000] [--output trace.json]
::        auto\trace_transcript.cmd --k 5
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

:run_trace_transcript
:: RAW TRANSCRIPT LIVE RAG TRACE CLI WRAPPER
:: Entrypoint: uv run python scripts/trace_transcript.py
::
:: FLAGS EXPLANATION (passed through via %*):
:: --transcript ..........: Path to raw transcript file (default: ../examples/transcripts/02_ambiguous.txt)
:: --base-url ............: FastAPI backend base URL (default: http://127.0.0.1:8000)
:: --k ...................: Top-k results per mode (1..50, default: 5)
:: --output ..............: Optional UTF-8 JSON file path to save the trace output
:: --help ................: Display CLI usage and exit
::
:: EXAMPLE:
::   auto\trace_transcript --k 5
uv run python scripts/trace_transcript.py %* || goto command_failed

echo [SUCCESS] Transcript trace completed.>&2
echo !DATE! !TIME!>&2
goto end

:command_failed
set "_EXIT_CODE=%ERRORLEVEL%"
echo [ERROR] Transcript trace failed with exit code %_EXIT_CODE%.>&2

:end
:: Restore the original environment variables and exit with the resulting exit code
endlocal & exit /b %_EXIT_CODE%
