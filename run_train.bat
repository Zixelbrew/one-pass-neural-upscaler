@echo off
REM Training run. Resumable: pass --resume checkpoints\run_last.pt
cd /d %~dp0
if not exist logs mkdir logs
if not exist checkpoints mkdir checkpoints
.venv\Scripts\python.exe src\train.py --tag run --steps 30000 --batch 8 --crop 256 --workers 0 --ckpt-every 500 --val-every 1000 2>&1 | tee logs\train_console.log
echo.
echo Done. Checkpoints in checkpoints\
pause
