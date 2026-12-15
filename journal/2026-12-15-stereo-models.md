# Стереоглубина: сравнение замороженных матчеров (15.12.2026)

Замер на `out/contact_rl/v3_01/bench0/frames.npz` (36 кадров, 4 эпизода, 736×448 matching grid),
эталон — renderer z левого глаза; критерий этапа 0: median ≤5 мм и valid ≥90% в зоне 0.15–1.2 м.
Скорость — один проход по Modal L4 (для LR-маски делается второй проход по перевёрнутой паре).
Все сети заморожены, без дообучения на синтетической глубине.

| Метод | valid | median, мм | p90, мм | с/проход | критерий |
|---|---:|---:|---:|---:|---|
| SGBM (block 5, 3-way) | 0.644 | 6.55 | 30.89 | CPU | ❌ |
| RAFT-Stereo Middlebury | 0.790 | 3.31 | 13.43 | — | ❌ |
| FoundationStereo ViT-small (11-33-40) | **0.926** | **1.21** | **4.74** | ~0.43 | ✅ |
| FoundationStereo ViT-large | **0.930** | **1.09** | **4.19** | — | ✅ |
| Fast-FoundationStereo 23-36-37, 8 iters | 0.886 | 1.85 | 8.03 | 0.100 | ❌ |
| Fast-FoundationStereo 23-36-37, 16 iters | 0.889 | 1.75 | 7.64 | 0.139 | ❌ |
| Fast-FoundationStereo 15-44-51, 8 iters | 0.876 | 1.69 | 6.52 | 0.099 | ❌ |
| Lite Any Stereo V2 S (LAS2-S) | 0.798 | 4.42 | 14.96 | 0.026 | ❌ |
| Lite Any Stereo V2 M (LAS2-M) | 0.843 | 2.46 | 8.47 | 0.036 | ❌ |
| Lite Any Stereo V2 L (LAS2-L) | 0.871 | 2.56 | 8.83 | 0.041 | ❌ |
| **Lite Any Stereo V2 H (LAS2-H)** | **0.893** | **1.64** | **5.85** | **0.049** | ❌ (valid −0.7 п.п.) |

## Решение

Выбран замороженный **Lite Any Stereo V2 H (LAS2-H)**: лучший баланс скорости и качества среди
лёгких моделей (в 2× быстрее Fast-FoundationStereo и в ~9× быстрее FoundationStereo ViT-small,
p90 5.85 мм, медиана 1.64 мм). По строгому критерию valid ≥0.90 не добирает 0.7 п.п.
(0.893); это принято как осознанное исключение ради скорости и размера. Просадка сосредоточена
на `espresso` (0.704 против 0.84 у FS) и `portafilter` (0.852 против 0.90).

**FoundationStereo ViT-small** остаётся эталоном качества (0.926 / 1.21 мм) и запасным
вариантом; **Fast-FoundationStereo** и LAS2-S/M/L — также запасные.

## Артефакты

- Скрипты: `experiments/probes/modal_apps/lite_stereo.py` (LAS2), `stereo_nets.py` (Fast-FoundationStereo),
  старый `stereo_bench.py`.
- Результаты: `out/contact_rl/v3_01/bench0/las2_{s,m,l,h}_*`, `ffs_23_36_37_8it_*`,
  `ffs_23_36_37_16it_*`, `ffs_15_44_51_8it_*`, `fs_vits_*`, `fs_vitl_*`.
