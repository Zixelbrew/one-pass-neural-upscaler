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

## Абляция ξ (30k шагов, одинаковые данные, 288 кадров eval)

| | с ξ | без ξ |
|---|---|---|
| PSNR | 37.62 | **37.68** |
| SSIM | 0.9550 | **0.9554** |
| LPIPS | **0.0356** | 0.0359 |
| temporal | 0.0323 | **0.0318** |
| flicker | 0.0221 | **0.0217** |

Вывод: в денойзере общий латент не даёт измеримого выигрыша — модель без него
даже чуть лучше по PSNR/temporal, чуть хуже по LPIPS. Все различия внутри шума.

Механизм оставлен для генеративного апскейла, frame generation и temporal-варианта
состояния (EMA между кадрами) — там есть что согласовывать.

Ошибка методики: ранняя оценка «+0.6 дБ у ξ» опиралась на 8 кадров в цикле
валидации обучения. Валидация расширена до 48 кадров (src/train.py:193).

## Состояние данных

180 клипов в data/train: 60 simple (0000–0059) + 120 complex со смещениями
(0060–0119 и 0120–0179). Архитектура/обучение не менялись.

## Отрицательный результат: общий ξ не лечит швы тайлинга

Гипотеза была, что швы между тайлами возникают из-за несогласованности
"стиля", и общий ξ (посчитанный с полного кадра) их уберёт.

Замер (clip0179, тайл 256, монолит как референс):

| режим | PSNR vs монолит | градиент (швы) |
|---|---|---|
| монолит | — | 0.00765 |
| тайлы, свой ξ | 35.57 | 0.00840 |
| тайлы, общий ξ | 35.17 | 0.00850 |

Общий ξ сделал чуть хуже. Причина: шов — это отсутствие контекста за
границей тайла, а не разная "манера" рисования. ξ описывает сцену целиком,
но не сообщает, что продолжается за краем.

Лечить надо перекрытием (тайл с полями) или передачей граничных пикселей,
а не глобальным состоянием. Скрипт: src/tile_xi_test.py.

## GAN: три попытки, все отрицательные

1. w_adv 0.1, D 1.56M → D коллапс до 0.88, PSNR 28.91
2. w_adv 0.02, lr 3e-5 → D коллапс до 0.71, PSNR 29.87
3. w_adv 0.005, R1=10, D 6.96M → D держится 1.4-1.9, но качество всё равно падает

Лучший чекпоинт (gan3_s4000): 31.02 PSNR, 0.0545 LPIPS против 31.52 / 0.0495
у supervised. Проигрыш по ВСЕМ метрикам, включая LPIPS.

Причина: процедурные текстуры на примитивах — генератору нечего дорисовывать.
PatchGAN рассчитан на натуральную статистику (трава, волосы, кожа), а у нас
гладкие кубы. Adversarial-лосс учит фабриковать структуру, которой нет.

Вывод: supervised LR — финальная модель. GAN — только с реальными данными.

## nr-record (Apex Neural Rendering): попытка записать реальные данные

Цель: получить настоящий игровой G-buffer с depth/motion/normals/albedo —
то, чего не хватает синтетике для GAN.

Что сделано:
- скачаны ANR FG V.B20 и nr-record 1.2 (Apex Compute);
- nr-record разложен в Cyberpunk 2077/bin/x64/OptiScaler/custom/nr-record;
- OptiScaler обновлён 0.9.86 -> 0.10.0-dev (пакет ANR);
- в OptiScaler.ini прописано Dx12Upscaler=nr-record и секция
  [nr-record] UpscalerIndex=0.

Результат: nr-record НЕ появляется в списке SR-апскейлеров OptiScaler
0.10-dev, в блоке Detected его нет. Лог OptiScaler.log пуст (0 байт) при
LogToFile=true и LogLevel=5, диагностировать нечем.

Вероятная причина: nr-record 1.2 рассчитан на OptiScaler 0.9.x, а в
0.10-dev механизм кастомных апскейлеров переделан (сборка dev).

Откат: Dx12Upscaler=dlss, игра работает. Бэкапы:
dxgi.dll.backup_0.9.86, OptiScaler.ini.backup_0.9.86.

Дальше: спросить в Discord ANR; либо FG-режим nr-record (нужен DLSSG),
либо готовые датасеты.

## Абляция ξ в LR и temporal EMA: оба не оправдались

Fine-tune LR без латента (30k шагов, те же данные):
- синтетика: PSNR 31.51 против 31.52 с ξ — ничья, LPIPS 0.0544 против 0.0495
  (с ξ чуть лучше), temporal 0.0389 против 0.0393 (без ξ чуть лучше).
- реальная сцена (20 кадров Minecraft): **29.95 против 29.37** — без ξ лучше
  на 0.58 дБ, SSIM 0.9268 против 0.9147.

Temporal EMA (xi_t = 0.85*xi_{t-1} + 0.15*enc, sequence dataset, seq=3, 12k):
- PSNR 30.62 на синтетике, 29.52 на сцене — хуже обоих вариантов.
- temporal 0.0097 (лучший из трёх) но LPIPS 0.0699 (худший на 30%).
- Вывод: стабильность куплена размытием, а не решена.

Итог: финальной моделью стал lr_noxi (checkpoints/lr_final.pt), 2.9M параметров.

Ошибки по пути:
- EMA на парах (не последовательностях) взрывает ξ до 309 — состояние
  перескакивает между сценами. Лечится только sequence dataset + нормировкой.
- model_lr.py при use_xi=False падал: f0 не создаётся, но код к нему обращался.
  Фикс: film() через getattr с проверкой use_xi.
- train_ema.py не пишет валидацию в лог — оценивать только через eval.py.

## v0.2: PBR dataset, +2.2 dB

The procedural dataset was the bottleneck. Replaced it with 40 Cycles clips
using real CC0 PBR textures (Poly Haven): 512x288, 16 spp, diffuse/normal/
roughness maps, 5 GB, ~26 s per clip on the GPU.

Result on the user scene (20 frames, 1080p): 32.11 dB vs 29.95 before, bicubic
25.52. Same architecture and parameter count - only the data changed.

Three things that cost time:

1. **Cycles defaults to CPU.** The first 11 clips rendered at 6 min each with
   the GPU at 1%. `sc.cycles.device = "GPU"` plus CUDA device enumeration
   brought that to 26 s.
2. **The LR schedule from a resumed checkpoint is dead.** `--resume` restores
   the cosine schedule at last_epoch=30000, so lr became 5e-11 and the model
   stopped learning while loss printed as nan. Added `--reset-lr`.
3. **GradScaler collapses and never recovers.** After enough non-finite
   batches it drops to the minimum scale, gradients come out as zero, and the
   weights stop changing - silently. Three checkpoints (s32000..s34500) are
   byte-identical in effect, all at 27.08 dB. Kept the best one (s31000, 32.59)
   as pbr_final.pt. The guard that skips non-finite batches helps but does not
   reset the scaler; that is the next fix.

## v0.5 attempt: adversarial fine-tuning on PBR - a fifth negative result

Trained a GAN on top of v03_final for 30,000 steps on the PBR dataset
(w_adv 0.005, R1 10 every 16 steps, lr D 3e-5). The discriminator survived the
run: D ended at 0.043, with 802 batches skipped by the new non-finite guard.

| | v03_final | GAN | |
|---|---|---|---|
| PBR validation PSNR | **32.68** | 32.23 | -0.45 dB |
| PBR validation LPIPS | 0.1163 | **0.0996** | -14% (better) |
| user scene PSNR | **32.14** | 31.31 | -0.83 dB |
| user scene LPIPS | **0.0559** | 0.0654 | +17% (worse) |

On the domain it trained on the trade is exactly what GAN is for: 0.45 dB of
accuracy bought 14% of perceptual quality. On the scene it never saw, both
metrics got worse.

Same shape as the PBR dataset result: the discriminator learned what Poly Haven
looks like, not what sharpness looks like. A single-texture-collection dataset
supports one style, and GAN amplifies that style rather than general detail.

Not shipped. v03_final stays the release model.
