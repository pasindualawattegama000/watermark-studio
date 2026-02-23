# How to Build the Watermark Batch Processor (.exe)

This guide explains how to build a standalone **WatermarkBatchProcessor.exe** so anyone can run the app without installing Python.

---

## What You Need

- **Windows** (7, 10, or 11)
- **Python 3.8 or newer** installed and on your PATH  
  - Download: https://www.python.org/downloads/  
  - During install, check **“Add Python to PATH”**
- **pip** (comes with Python)

---

## Option 1: Quick Build (recommended)

1. Open **Command Prompt** or **PowerShell**.
2. Go to the project folder:
   ```bat
   cd "c:\Users\pasin\Documents\license plate"
   ```
   (Or use your actual path to the folder that contains `watermark_app.py` and `build.bat`.)

3. Run the build script:
   ```bat
   build.bat
   ```

4. When it finishes, the executable is here:
   ```
   dist\WatermarkBatchProcessor.exe
   ```

You can copy **WatermarkBatchProcessor.exe** to any Windows PC and run it; no Python or other install is required.

---

## Option 2: Manual Build

If you prefer to run the steps yourself:

1. **Open Command Prompt** in the project folder (same as above).

2. **Install build dependencies:**
   ```bat
   pip install pyinstaller Pillow
   ```
   Or use the requirements file:
   ```bat
   pip install -r requirements-build.txt
   ```

3. **Run PyInstaller:**
   ```bat
   pyinstaller --noconfirm watermark_app.spec
   ```

4. **Find your .exe:**
   ```
   dist\WatermarkBatchProcessor.exe
   ```

---

## Project Files Used for Building

| File | Purpose |
|------|--------|
| `watermark_app.py` | Main application (source code) |
| `watermark_app.spec` | PyInstaller configuration (one exe, no console, includes Pillow) |
| `build.bat` | Runs `pip install` and `pyinstaller` for you |
| `requirements-build.txt` | Optional: list of packages needed to build |

---

## After Building

- **Distributing:** Copy only `dist\WatermarkBatchProcessor.exe`. Users do not need Python or Pillow.
- **Config:** When users run the exe, a `watermark_config.json` file is created in the same folder as the exe if they select a watermark (saved for next time).
- **First run:** The exe may take a few seconds to start the first time while it unpacks.

---

## Troubleshooting

| Problem | What to try |
|--------|-----------------|
| `pip` not found | Reinstall Python and tick “Add Python to PATH”, or use `python -m pip` instead of `pip`. |
| `pyinstaller` not found | Run `pip install pyinstaller` then try the build again. |
| Build fails with PIL/Pillow errors | Run `pip install --upgrade Pillow pyinstaller` and build again. |
| Antivirus blocks the exe | Some antivirus software flags PyInstaller exes. You can add an exception or build on another PC and copy the exe. |

---

## Running Without Building (development)

To run the app directly with Python (no exe):

```bat
pip install Pillow
python watermark_app.py
```
