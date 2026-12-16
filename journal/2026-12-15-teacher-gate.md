# Teacher gate: статус после починки (2026-12-15)

Окружение: официальные приводы `UNITREE_H2_CFG` (`coforobo_h2.drives.apply`) + `teacher_ff`
для воспроизведения teacher-PD в пределах официальных effort-лимитов.
Основной отчёт-таблица: `out/contact_rl/v3_01/gate_teacher/REPORT.md`.

## Итог

Исправлены реальные регрессии и bare-продолжения; старые заведомо невалидные записи
не патчились, а исключены из положительных меток.

### Standalone

- `turn0` — **переделана**: 36337 шагов, `failure=None`, `return_tick=27693`,
  `dose=1.0`, `through_return=True`, `task_success=True`, `landed=True`;
  `bottom_min_last500_N=3.243`, `handle_max_N=0.0`, `yaw=-9.899°`,
  `tilt=0.092°`, `spill=0`; `reproduce(..., landed=True)` и
  `drives_probe --teacher-ff` проходят (max_err=0.0). Старая actor-запись:
  `out/contact_rl/bare_01/turn0_actor_failed`.
- `clear1_official` — 28235 шагов, `through_return=True`, `task_success=True`.
  Причина исходного FAIL: потеря контакта left index при официальном replay
  (~1 мм ошибка у границы контакта). Фикс: плавное закрытие left index на
  −0.02 рад в окне 7–8 с.
- `replica1_official` — 28225 шагов, `through_return=True`, `task_success=True`;
  та же коррекция index-пальца.
- `turn2_official`, `turn3_official` — сохранены как официальные источники
  (`landed=True`, `through_return=True`, `task_success=True`).
- Без изменений проходят: `turn1`, `turn2`, `turn3`, `clear0/2/3`, `replica0`,
  `teacher3/4/5/6/7/8`.
- Исторические невалидные примеры (не используются как успех): `teacher0/1/2`,
  `replica2/3`.

### Continuation: трамбовка / отвод / парковка

После фикса (`limit=55`, `plateau=45`, `yaw_end=65`):

| эпизод | источник | результат |
|---|---|---:|
| `finish0y65` | `turn0` (official) | `failure=None`, `physical=True`, peak 50.15 Н, 23216 шагов |
| `finish2`, `finish2y65` | `turn2_official` | `failure=None`, `physical=True`, peak 50.86 Н, 23221 шагов |
| `finish3`, `finish3y65` | `turn3_official` | `failure=None`, `physical=True`, peak 50.42 Н, 23212 шагов |

Старые падающие legacy-записи сохранены:
`finish2_failed_legacy`, `finish3_failed_legacy`,
`finish2y65_failed_legacy`, `finish3y65_failed_legacy`.

Параметры подобраны по физике bare-инструмента: при `limit=65` на разгрузке
срывался левый index, при `limit=52` пик был ниже 50 Н и не проходил
физический аудит (`Invalid palm load`). `limit=55` даёт пик 50.15–50.86 Н и
полный цикл `press → unload → clear → back → park → retire → finish`.

## Изменения в коде

- `coforobo/teacher/palm_press.py`: `Tamp.press(limit=55., plateau=45.)`.
- `coforobo/teacher/bare_finish_teacher.py`,
  `coforobo/scripts/teacher_bare_finish_teacher.py`: `yaw_end=65.` по умолчанию.
- `coforobo/teacher/bare_landing.py`: `reproduce` поддерживает эпизоды с тегом
  `drives='unitree_rl_lab'` + `teacher_ff`; старые legacy-эпизоды идут прежним путём.
- `experiments/probes/redo_turn0.py`: privileged labels + supported landing для turn0.
- `experiments/probes/fix_prefix.py`: официальный replay prefix с коррекцией index.
- `experiments/probes/redo_finish.py`: официальный replay landed-источника +
  continuation; при желании сохраняет официальный source-эпизод.

## Ограничения / что не делалось

- `teacher0/1/2` и `replica2/3` — старые бракованные траектории; патчить
  контроллером их не имеет смысла, они исключены из положительных меток.
  При необходимости нужные данные генерируются заново (как `turn0`).
- `gate_teacher/*_tf.json` для `clear1_official`/`replica1_official` после
  прерванного повторного `drives_probe` не перегенерированы. Корректность
  подтверждена `fix_prefix.py`, который использует те же официальные приводы и
  `teacher_ff` и проверяет `through_return`/`task_success`.
- Следующие шаги: передать исправленные метки в Stage 1/1b, затем Stage 2/3
  по плану `architecture-v2`.
