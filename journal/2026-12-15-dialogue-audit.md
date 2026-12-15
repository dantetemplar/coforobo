# Дополнения из диалогов pi-agent после синхронизации 23:25 (15.12.2026)

Проверены все jsonl-сессии проекта в `~/.pi/agent/sessions/--home-dante-Projects-dantetemplar-coforobo--/`. [2026-12-14-status-restored.md](2026-12-14-status-restored.md) (архивный снимок) восстанавливался в 23:25 14.12 по восьми сессиям, но после этого в рабочих сессиях остались решения, результаты и предупреждения, которых в журнале не было. Здесь они собраны.

## 1. Git, LFS, публичный репозиторий и WebM (00:25–00:40 15.12)

- Создан публичный репозиторий **https://github.com/dantetemplar/coforobo** (ветка `main`), первый коммит `563d045 Initial commit`: 677 файлов, из них 85 в LFS (~94 МБ — STL-меши `h2`, `media/`, `media/replays/`, картинки `docs/`); без LFS ~3.3 МБ объектов.
- `.gitattributes`: `* text=auto` + LFS для `mp4/jpg/jpeg/png/webp/gif/stl/STL/obj/glb/gltf` (позже добавлен `*.webm`). `.gitignore` дополнен `/modal.txt`, `.ralph/`, `*.pyc`, `.pytest_cache/`, `.ruff_cache/`, `*.log`, `.DS_Store`.
- `out/replays/` (23 файла, 56 МБ) перенесён в `media/replays/`, ссылки поправлены (при этом `make replay-videos` по-прежнему пишет в `out/replays/`).
- `.ralph/` удалён из рабочего дерева и истории (логи Ralph остались в журнале и в более ранних коммитах/копиях; в `journal/2026-12-14-status-restored.md` и `journal/2026-12-14-stable-log.md` остались исторические упоминания).
- Все 12 трекаемых видео пережаты в WebM (VP9, CRF 32, без звука): `media/` 10.1 → 3.2 МБ, `media/replays/` 55.5 → 22.3 МБ, итого 65.6 → 25.5 МБ (−61%), SSIM ~0.995; коммиты `2621603` и `ca7cfaa`.
- **Важно:** `modal.txt` с токеном не попал в коммит (в ignore), но ранее лежал открытым текстом; пользователю рекомендовано отозвать старый токен. В первом коммите остались старые mp4 (~94 МБ LFS), возможен squash + `git lfs prune` позже.
- Параллельно с git-сессией другая сессия чистила legacy; git-сессия коммитила только свои 29 файлов, не трогая чужие staged-удаления.

## 2. Обсуждение разделения main и экспериментов (00:39–00:40 15.12)

Ответ на вопрос «как удобнее разделять эксперименты и кодовую базу, чтобы в main была только основная архитектура» (решение не зафиксировано как принятое, реализации не было):

- Принцип: эксперименты зависят от ядра, ядро от экспериментов — никогда.
- Варианты: A) ветки `exp/*` в одном репо; B) отдельный репо `coforobo-experiments` с зависимостью ядра по git+sha; C) монорепо `experiments/` в main (как сейчас).
- Рекомендация: **гибрид A + B** — активные эксперименты короткоживущими ветками `exp/<name>` от `main`, завершённые в архив (второй репо или orphan-ветка `archive/experiments`), в `main` возвращается только ставшее ядром + отчёт `docs/experiments/<name>.md`.
- В `main` видеть `coforobo/`, `h2/`, `wbc/`, конфиги, `docs/` (architecture/sources/experiments), `media/`; за пределы — `experiments/*`, `mcp_flow/` (как отдельный эксперимент), старые статус-логи и исторические разделы README. Полезен тест-страж: `coforobo/`, `h2/`, `wbc/` не импортируют `experiments` и `mcp_flow`.
- Артефакты `out/` в git не идут; большие видео/веса — внешнее хранилище со ссылкой и SHA-256. Экспериментам с torch/Modal не менять lock `main`.

## 3. `h2/`: источники, отказ от скачивания, README (01:27–01:57 15.12)

- Уточнено происхождение `h2/`: тело H2 — `h2_mujoco.xml` + STL из `unitree_mujoco` (1eb6642e) и `H2.urdf` + wrist-меши из `unitree_ros` (42af0795); кисти Dex3-1 — `g1_with_hands.xml` + 16 STL из MuJoCo Menagerie (526cc497); приводы — `UNITREE_H2_CFG` из `unitree_rl_lab` (isaaclab3.0), сверены с `h2_constants.py` из `unitree_rl_mjlab`.
- **`unitree_rl_mjlab` не является drop-in заменой ассетов**: у его H2 нет head-суставов (29 вместо 31), жёсткие `*_hand_link` без артикулированных пальцев, другие смещения запястий, нет актуаторов и URDF. Замена тела сломала бы порядок 31+14 суставов SDK2 и тесты `h2/`.
- По просьбе пользователя **удалён скрипт скачивания `fetch.py`**: вместо него в `README.md`/`h2/README.md`/`docs/sources.md` оставлены прямые ссылки на закреплённые файлы и коммиты; пути `DATA/ROBOT/XML/...` инлайнятся в 4 модуля, отдельного `paths.py` нет.
- Корневой `README.md` переведён на английский; подробный блок про приводы/ассеты/таблицу проверок убран из корневого README и перенесён в `h2/README.md` и `journal/2026-12-14-status-restored.md` (архив).

## 4. Чистка `data/` (01:16–01:20 15.12)

- `data/` уменьшена с ≈680 МБ до ≈148 МБ: удалены `data/camera0.mp4` (200 МБ), `data/camera0.prefix.mp4` (30 МБ), весь кэш `data/barista/` (327 МБ). В `docs/sources.md` добавлена заметка, что видео DK1 и BARISTA локально не хранятся и восстанавливаются через `coforobo.world.fetch`/`demonstrations.py` и `make barista`; ссылки и лицензии оставлены.
- Оставлены `data/h2` (симлинк), `data/g1` (симлинки/ассеты), `data/equipment` (38 МБ), `data/dino` (85 МБ весов DINOv2), `data/tracks/`, `states.parquet`, `episodes.parquet` (~10 МБ).
- Главный объём по-прежнему занимает `out/` (~95 ГБ, из них `out/contact_rl/stable_01` ~46 ГБ).

## 5. Типизация и проверки (01:03–01:50 15.12)

- `ty check coforobo h2`: **922 диагностики → 0** (All checks passed), `ruff check --no-cache h2 wbc coforobo experiments` чисто; `make h2-test` 12/12, `make wbc-test` 12/12 (1 skipped), `make v3-test` 47/47.
- Добавлен dev-пакет `mujoco-stubs==4.1.0.1` (совпадает с mujoco 4.1.0; `typed-mujoco` проверен и отвергнут — 1012 диагностик против 922); `cv2/trimesh/numpy/PIL/torch/av` уже с `py.typed`/`.pyi`; для `fcl`/`igl` стабов нет. После `uv add` из `.venv` пропал `torch` из extra `dino`, восстановлен `uv sync --extra dino`.
- Отдельно разобрана причина преждевременных остановок агента в длинной задаче: инструменты исправны, агент сам завершал ход промежуточным отчётом (в трейсе 952 хода `toolUse`, 47 `stop`). В `~/.pi/agent/APPEND_SYSTEM.md` добавлен раздел `Completion discipline` (не завершать ход, пока проверка не проходит или нет реального блокера), бэкап `/tmp/APPEND_SYSTEM.md.bak`. Проверено на изолированных задачах `pi -p`; правило подхватывается новыми сессиями.
- Попутно исправлены две runtime-регрессии типизации: `cell_data.pack/unpack` возвращают `np.ndarray` для `cv2.imdecode`; `test_press` использует `Powder`, а не `Bed`.

## 6. WBC-база (01:58–02:11 15.12)

Сессия про `wbc-mjlab` vs `mjlab` зафиксирована отдельно: [2026-12-15-wbc-baseline.md](2026-12-15-wbc-baseline.md). Кратко: база — `mjlab` + `wbc-mjlab` как WBC-надстройка, без форка/вендоринга; пины `mjlab==1.6.1`, `wbc-mjlab==0.0.6`, `warp-lang==1.14.0`; приватные runtime-доступы только в `wbc/src/coforobo_wbc/compat.py`; стражи в `wbc/tests/test_architecture.py`; точка пересмотра — этап 6 архитектуры. Уже внесено в devlog и проверено `make check` (wbc 16 тестов, 1 skip).

## 7. Аудит структуры `coforobo/` и `h2/` (01:58–02:17 15.12, в работе)

Вердикт из диалога: **`h2/` в целом структурирован нормально, `coforobo/` — нет**; смешаны слои, есть циклы и core зависит от `experiments/` и `out/`.

- `h2/`: `servo.py` содержит кофейную логику (`basket`, `left_hand_mount`, `right_hand_index_1_link`, relief/descent/yaw damping), хотя README обещает robot-only; `assembly.py` всё ещё содержит старые kp 650/1500 до `drives.apply_spec`; `params.py` смешивает robot-metadata и mjlab-специфику (`IMU_SENSOR`, `ACTION_SCALE`); README ссылался на удалённые пути и не описывал `servo.py`.
- `coforobo/`: циклы `env.bare → audit.bare_score → env.bare` и `audit.barista → env.bare → env.cell_env → audit.cell_score → audit.tamp_score → audit.barista`; `scene.tools.portafilter → env.replay_sensors → scene.pickup`; `perception.fisheye/stereo_rgbd → env.cell_view → perception.head_camera`; core-модули (`env.cell_teacher`, `audit.held_audit/bare_review/audit_bare/audit_tamp` и тесты) импортируют `experiments.teacher.*`.
- Слои перемешаны: в `env/` физика + рендер + учитель + датасет + IL-интерфейс + геометрия + сброс + возмущения; в `scene/` сборка + IK + BC-обучение + скриптовые циклы + трекинг + обученная модель + геометрия инструментов; `coforobo/policy/` пуст, а политики в `control/` и `scene/`; в `audit/` рядом ядра и CLI серий; в `perception/` модель камеры + рендер + эвристика станции + DINO-обёртка со скачиванием весов.
- Пути `ROOT/OUT/CHECKPOINT/WEIGHTS` переопределяются в 8+ модулях; `control/estimator.py` и `arms.py` загружают `out/wbc_pickup_h2.xml` (в чистом checkout без `out/` не создадутся); CLI `if __name__ == '__main__'` в библиотечных модулях; legacy `COFOROBO_ROBOT` H2/G1, заглушки `audit_bare.actor`/`audit_cell.verify_pi`, пустой `coforobo/policy/`; `uv build` корня не собирает пакет (нет build-system), в отличие от `h2/`.
- Предложенная целевая схема: `config.py`, `types.py`, `util/`, `env/{plant,scenes,interface}`, `control/`, `perception/`, `scene/`, `motion/`, `teacher/`, `data/`, `policy/`, `audit/{kernels,scripts}`, `tests/`; вынести `servo` из `h2` или отделить кофейную часть; убрать старые kp из `assembly`; вынести CLI; разорвать `core → experiments` и циклы; добавить architecture-тест на запрет импорта `experiments` из `coforobo` и циклов слоёв.
- Пользователь ответил «Исравляй»; на момент аудита диалогов правки в этой ветке ещё шли (в рабочем дереве уже появились `coforobo/teacher/core.py` и переносы teacher-модулей), отдельного итогового отчёта в журнале пока нет — при завершении дописать сюда/в devlog фактические результаты и проверки.

## 8. RGB-D энкодер: исследование вместо DINOv2 + MLP

Полный ответ сессии от 02:15–02:17 15.12 вынесен в [2026-12-15-rgbd-encoder-research.md](2026-12-15-rgbd-encoder-research.md), ссылка добавлена в [architecture-v2](2026-12-14-architecture-v2.md) (разделы 2.2 и 6.6). Кратко: отдельный замороженный depth-энкодер DeFM ViT-S/14 + RGB-энкодер + StereoPatch-подобное cross-attention слияние; невалидные пиксели — отдельный unknown-geometry токен, глубина log-нормализуется; альтернативы DINOv3-S+/16, C-RADIOv3-B, SeeR-VLA pointmap; 448×352 не кратно 14 (нужно 448×350).
