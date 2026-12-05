# PROGRESS

Живой чек-лист. Обновляется по ходу работы. После паузы читать отсюда.

## Статус

- [x] Окружение: venv py3.12, torch 2.14.1+cu126, CUDA 12.6, RTX 3060 12GB sm_86
- [x] Blender 5.3 найден (`C:\steam\steamapps\common\Blender\blender.exe`), headless работает
- [x] Разобран API Blender 5.3 (компоситор переехал, см. «Находки»)
- [x] Генератор датасета: сцена + рандомизация + 5 пассов + лоурез с jitter
- [x] Калибровка motion vectors (знак, масштаб) — подтверждено варпом
- [x] Модель 2.15M параметров, FP16, 662 MB VRAM на 640×360
- [x] Датасет-загрузчик (пары кадров, кроп, view-space нормали, компенсация jitter)
- [x] Трейнер (Charbonnier + LPIPS + temporal + flicker, AMP, resume)
- [x] Smoke-тест трейнера: loss падает, ~1 it/s при batch 4 (во время рендера)
- [x] Рендер датасета: 60 клипов × 48 кадров, 640×360 (24 ГБ, ~16 мин)
- [x] Полное обучение: 30000 шагов (run2, после фикса тонмаппинга), 3.4 ч
- [x] eval: метрики + латентность + side-by-side + видео
- [x] README с измеренными цифрами
- [x] Сложная геометрия: +60 клипов (subdivision, displace, 3–7 ламп, RT)
- [x] Дообучение 15k шагов на смеси 50/50 (ft_last.pt)
- [x] Двухдоменный eval: simple 38.05 / complex 33.49 vs бикубик 31.50 / 27.32
- [ ] README + LOG + сэмплы

## Находки (не переоткрывать)

### Blender 5.3 API
- Движок: `BLENDER_EEVEE` (Cycles есть, но не в enum — выставляется напрямую).
- Компоситор: `scene.compositing_node_group` (не `scene.node_tree`).
- `CompositorNodeRLayers` outputs появляются только после `view_layer.use_pass_*`.
- `CompositorNodeOutputFile`:
  - `format.file_format` принимает **только** `OPEN_EXR_MULTILAYER`;
  - слоты: `of.file_output_items.new(socket_type, name)`, где socket_type ∈
    {`RGBA` для цвета, `FLOAT` для глубины, `VECTOR` для нормалей/MV}; `IMAGE` не принимается;
  - без items и без `write_still=True` ничего не пишет.
- Один EXR = несколько **parts**, по одной на слот (не каналов внутри одной части).
- `Action.fcurves` больше нет (slotted actions) → интерполяцию ставить через
  `preferences.edit.keyframe_new_interpolation_type`.
- Относительные пути резолвятся от корня диска (`C:\data\...`) → всегда абсолютные.
- `OPEN_EXR_MULTILAYER` недоступен в `render.image_settings` (только в нодах).

### Motion vectors (проверено эмпирически)
- В пикселях полного разрешения, **не** нормированы.
- `sample(frame_t, x - v) ≈ frame_{t-1}`, т.е. v = смещение из t-1 в t.
- Работают **без** motion blur — MB можно не включать (экономия времени).
- Канал Z дублирует X (артефакт), используем только X и Y.
- Проверка: ошибка варпа 0.023 → 0.0058 (в 4 раза) на тестовой сцене.

### Данные
- Depth: `Z` в метрах, фон (нет геометрии) = 1e10 → маскировать.
- Normal: **world space** → конвертировать в view (`n @ R`, R из `cam.matrix_world`).
- Albedo = Diffuse Color pass, валиден только для dielectric (metallic=0).
- Субпиксельный jitter пишется в `fXXXX_lr.npz` как `jitter` (пиксели full-res),
  датасет компенсирует его через grid_sample.

## КРИТИЧНО: тонмаппинг (найдено после первого прогона)

Первый прогон (30000 шагов) дал val PSNR **0.24** — модель развалилась.
Причина: Blender рендерит **линейный HDR**, `view_transform` остался `Standard`
(патч на AgX не применился — не совпал отступ). В датасете **9.5% пикселей > 1.0**,
максимум до 6.9, а голова модели клампит в [0,1] → эти области недостижимы.

Фикс: `tonemap_np(x) = 1 - exp(-x)` в `dataset.build_frame_input` (и в eval/preview).
Данные перерендеривать НЕ нужно — тонмаппинг на лету.
После фикса на 300 шагах: l1 0.012 (было 0.095), val PSNR **29.96**.

Проверка на старой (кривой) модели всё же показала потенциал:
clip0010 (без хайлайтов) full PSNR **36.43** против bicubic 28.75 → **+7.7 дБ**.

## Заметки по обучению

- Первый запуск еле полз (2% GPU): DataLoader с num_workers=0 + случайная выборка
  по всем клипам убивали кэш. Лечится `ClipGroupedSampler` (клипы перемешиваются,
  кадры внутри клипа тоже, но читается один клип за раз).
- Предыдущий кадр считается под `no_grad` — он только цель для temporal-терма.
- `xi_std` в логе: следим, чтобы ξ не коллапсировал в константу. Растёт 0.03→0.07.
- Скорость ~1 it/s (два forward на шаг + LPIPS), 30000 шагов ≈ 8-9 ч.

## Параметры прогона

```
res 640x360, lr-scale 2 (320x180), 60 clips x 48 frames, gt-samples 32, lr-samples 2
seed 7 (train), модель Net(base=40, xi=64), crop 256, batch 8
```

## РЕЗУЛЬТАТ (30k шагов, 6 held-out клипов)

| метрика | bicubic | модель |
|---|---|---|
| PSNR | 31.50 | **37.62** |
| SSIM | 0.868 | **0.955** |
| LPIPS | 0.185 | **0.036** |
| temporal | 0.0371 | **0.0323** |
| flicker | 0.0278 | **0.0221** |

Латентность (FP16, batch 1): 640×360 — 17.3 мс / 218 МБ; 720p — 65.2 мс / 722 МБ;
1080p — 145.1 мс / 1567 МБ. На 1080p это 7 fps — НЕ real-time, писать честно.

torch.compile на Windows не работает (нет Triton) — только FP16. Ускорение: предсказание
в половинном разрешении + апскейл, TensorRT, меньше каналов на первом уровне.

## Результат после дообучения (ft_last.pt)

| метрика | simple bicubic | simple model | complex bicubic | complex model |
|---|---|---|---|---|
| PSNR | 31.50 | **38.05** | 27.32 | **33.49** |
| SSIM | 0.868 | **0.956** | 0.852 | **0.953** |
| LPIPS | 0.185 | **0.033** | 0.210 | **0.039** |
| temporal | 0.0371 | **0.0324** | 0.0452 | **0.0346** |

Домены не конкурировали: simple вырос 37.62 → 38.05 при добавлении сложных.
Плато на complex ~33 dB после 10k шагов — ограничение объёма данных, не архитектуры.

Латентность (ft, FP16): 640×360 — 20.0 мс; 720p — 77.2 мс; 1080p — 164.5 мс.

## Как продолжить

```bash
# рендер (резюмируемый — готовые клипы пропускаются)
blender.exe -b --factory-startup --python tools/gen_dataset.py -- \
  --out data/train --clips 60 --frames 48 --res 640x360 --seed 7

# обучение (резюмируемое)
.venv/Scripts/python.exe src/train.py --resume checkpoints/run_last.pt --tag run

# метрики
.venv/Scripts/python.exe src/eval.py --ckpt checkpoints/run_last.pt --latency
```
