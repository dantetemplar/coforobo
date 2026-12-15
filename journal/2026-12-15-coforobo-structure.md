# Рефакторинг структуры `coforobo/` и `h2/` (15.12.2026)

Цель: разорвать слои и циклы, убрать зависимость ядра от `experiments/`, вынести teacher-код и task-специфику из `h2/`.

## Что перемещено

- `experiments/teacher/*` → `coforobo/teacher/*` (ядро больше не импортирует `experiments`).
- `env/cell_teacher.py` → `teacher/core.py` (сохранённые teacher-утилиты; скоринг импортируется лениво в `record`).
- `env/cell_data.py` → `dataset.py` (IL-датасет; больше не зависит от `audit`; `restore_domain` перенесён в `env/cell.py`).
- `env/cell_view.py` → `rendering.py` (`SurfaceView`, `Eyes`; рендер больше не в `env`).
- `env/replay_sensors.py` и `env/grinder_fork.py` → `scene/` (геометрия/спеки сцены).
- `scene/pickup_bc.py` → `policy/pickup_bc.py` (`policy/` больше не пустой).
- `scene/wrist_observer.py` → `control/wrist_observer.py`.
- `scene/track.py` → `perception/track.py`.
- `h2/src/coforobo_h2/servo.py` → `coforobo/control/servo.py` (`h2/` снова robot-only; task-логика портафильтра/темпа ушла из робота).
- Добавлены `coforobo/paths.py` (единые ROOT/DATA/OUT), `coforobo/util.py` (digest/save/load), `coforobo/config.py` (рабочая область портафильтра).

## Что исправлено в `h2/`

- `assembly.py` сразу пишет официальные `kp/kv` из `drives` вместо legacy 650/1500.
- Из `params.py` убраны task/mjlab-константы `IMU_SENSOR` и `ACTION_SCALE` (перенесены в `coforobo_wbc`).
- `h2/README.md` приведён в соответствие (убран удалённый `experiments/common/proprio.py`, исправлены пути).

## Проверки

- `coforobo/tests/test_structure.py`: запрет импорта `experiments` из `coforobo`, проверка направлений слоёв, отсутствие циклов top-level импортов, централизация путей, robot-only `h2/`.
- `make check`: lock, h2 12/12, wbc 16 (1 skip), v3 47 + structure test, Ruff чистый.

## Продолжение: CLI и legacy G1

- Все CLI-точки входа вынесены из библиотечных модулей:
  - `coforobo/scripts/` — dataset/fusion/wrist observer/DINO/pickup BC/сцены/экспорт инструментов и teacher-раннеры;
  - `coforobo/audit/scripts/` — все CLI аудитов;
  - библиотечные модули теперь только импортируются, `if __name__ == '__main__'` остался только в `scripts/`.
- Удалены legacy-ветки G1 из `scene/{robot,retarget,motion,pickup}.py`; `COFOROBO_ROBOT` больше не используется. `scene/robot.assemble()` снова собирает H2 и присоединяет `station.xml` (заодно исправлена регрессия, когда возвращалась только станция).
- `test_structure.py` дополнительно запрещает CLI в библиотечных модулях.

Осознанно оставлено: `control/arms.py` и `control/estimator.py` читают `out/wbc_pickup_h2.xml` — этот MJCF использует порядок приводов/суставов plant/teacher (`out/pickup.xml`), отличный от `coforobo_h2.model.load()`; путь централизован через `paths.OUT`.
