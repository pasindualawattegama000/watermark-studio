@echo off
REM Build Watermark Batch Processor into a single .exe (no Python required to run)
echo Installing PyInstaller and Pillow...
pip install pyinstaller Pillow

echo.
echo Building executable...
pyinstaller --noconfirm watermark_app.spec

if %ERRORLEVEL% equ 0 (
    echo.
    echo Done. Your .exe is here:
    echo   dist\WatermarkBatchProcessor.exe
    echo.
    echo You can copy that single file to any Windows PC and run it.
) else (
    echo Build failed.
    exit /b 1
)
