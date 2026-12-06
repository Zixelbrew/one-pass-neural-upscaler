@echo off
REM Night pipeline: wait for the running ablation to finish, then evaluate it
REM and render more complex-geometry clips.
cd /d %~dp0
set PY=.venv\Scripts\python.exe
if not exist logs mkdir logs

echo [%TIME%] waiting for ablation to finish... >> logs\night_pipeline.log

:wait
wmic process where "name='python.exe'" get commandline 2>nul | findstr /I "train.py" >nul
if not errorlevel 1 (
  ping -n 61 127.0.0.1 > nul
  goto wait
)

echo [%TIME%] ablation finished, evaluating >> logs\night_pipeline.log
%PY% src\eval.py --ckpt checkpoints\noXi_last.pt --clip-range 0000:0060 --val-clips 6 --max-frames 48 --out samples\eval_noxi >> logs\night_eval_noxi.log 2>&1
echo [%TIME%] eval noXi done >> logs\night_pipeline.log

%PY% src\eval.py --ckpt checkpoints\run2_last.pt --clip-range 0000:0060 --val-clips 6 --max-frames 48 --out samples\eval_run2_ref >> logs\night_eval_run2.log 2>&1
echo [%TIME%] eval run2 done >> logs\night_pipeline.log

echo [%TIME%] rendering 60 complex clips (seed 51, offset 120) >> logs\night_pipeline.log
"C:\steam\steamapps\common\Blender\blender.exe" -b --factory-startup --python tools\gen_dataset.py -- --out data\train --clips 60 --clip-offset 120 --frames 48 --res 640x360 --gt-samples 32 --lr-samples 2 --complexity complex --seed 51 >> logs\gen_complex3.log 2>&1

echo [%TIME%] all done >> logs\night_pipeline.log
echo.
echo Night pipeline finished.
