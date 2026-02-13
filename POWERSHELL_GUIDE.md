# 🔧 PowerShell Quick Start

If you're using **PowerShell** (like in your case), use these commands:

## Step 1: Verify System
```powershell
python verify_system.py
```

## Step 2: Start Backend (Terminal 1)
```powershell
.\start_backend.ps1
```

**Wait for:**
```
✓ Model loaded successfully
INFO:     Uvicorn running on http://0.0.0.0:8000
```

## Step 3: Start Frontend (Terminal 2)
```powershell
.\start_frontend.ps1
```

**You should see:**
```
✓ Starting local web server for frontend...
   Frontend URL: http://localhost:8001
   API URL (backend): http://localhost:8000
```

## Step 4: Open Browser
Visit: **http://localhost:8001**

---

## Why the `.\` prefix?

PowerShell requires the `.\` prefix to run local scripts for security reasons. The dot means "current directory."

**Options:**
- Use `.\start_backend.ps1` ✅ (Recommended for PowerShell)
- Use `.\start_backend.bat` ✅ (Also works)
- Use `cmd /c start_backend.bat` ✅ (Alternative)

---

## Testing the API

```powershell
# Test if backend is running
curl http://localhost:8000/health

# Or with Invoke-WebRequest
Invoke-WebRequest http://localhost:8000/health | Select-Object -ExpandProperty Content
```

---

## Quick Reference

| Action | Command |
|--------|---------|
| Verify system | `python verify_system.py` |
| Start backend | `.\start_backend.ps1` |
| Start frontend | `.\start_frontend.ps1` |
| Test API | `python test_api.py` |
| Alternative backend | `python backend\backend.py` |
| Alternative frontend | `python -m http.server 8001` (from frontend/ folder) |

---

## Troubleshooting PowerShell Issues

### Error: "cannot be loaded because running scripts is disabled"
```powershell
# Run this once to allow scripts:
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Error: "The term 'python' is not recognized"
```powershell
# Make sure venv is activated:
.\venv\Scripts\Activate.ps1
```

### Want to go back to CMD?

If you prefer using regular Command Prompt (cmd.exe), just use:
```cmd
start_backend.bat
start_frontend.bat
```

---

## You're Ready! 🚀

Your PowerShell commands are:
1. `python verify_system.py`
2. `.\start_backend.ps1`
3. `.\start_frontend.ps1`
4. Open http://localhost:8001

Enjoy! 🛡️
