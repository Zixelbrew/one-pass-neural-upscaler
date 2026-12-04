@echo off
REM Full dataset render. Resumable: finished clips are skipped.
cd /d %~dp0
if not exist logs mkdir logs
"C:\steam\steamapps\common\Blender\blender.exe" -b --factory-startup --python tools\gen_dataset.py -- --out data\train --clips 60 --frames 48 --res 640x360 --seed 7 >> logs\gen.log 2>&1
echo Done. See logs\gen.log
pause
