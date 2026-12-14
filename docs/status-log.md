# Coforobo — восстановленный журнал проекта

Восстановлено по чатам pi-агента 14.12.2026; обновлено и синхронизировано с логами 14.12.2026 23:25 +03.
Основной источник — 8 сессий в
`~/.pi/agent/sessions/--home-dante-Projects-dantetemplar-coforobo--/` (всего ≈172 МБ),
дополнительно сверено с `.ralph/h2-night.md`, `.ralph/h2-stable.md`,
`out/contact_rl/stable_01/*` и документацией в `experiments/`, `mcp_flow/`, `docs/`.

> Это не только ralph-лог: кроме двух автоматических циклов (`h2-night`, `h2-stable`)
> в чатах были отдельные рабочие сессии по видео, VLM-учителю, камерам, презентации
> и рефакторингу репозитория. Ниже восстановлена вся хронология.

## 1. Цель и постоянные ограничения

- Симулированный бариста на **Unitree H2 + WBC-Mjlab**: полный цикл от пустых рук
  до помола, возврата, темпирования и удержания рожка; варка эспрессо вне рамок.
- Робот работает **без выделенного детектора объектов**: стереокамеры H2 (позже —
  модель fisheye H2/H2 EDU), углы/скорости/моменты суставов, две IMU, тактильные
  датчики Dex3-1 (33 точки на кисть, 66 всего).
- Обучение: ретаргетинг → imitation learning / BC → DAgger → сенсорная обратная
  связь → PPO/RL. Учитель и привилегированная информация допустимы только в обучении,
  офлайн-разметке и независимых аудитах, но не на исполнении.
- Запрещены скрытые привязки, телепортация, подмена состояния, скриптовые скиллы,
  IK/готовые траектории/таймеры/фазы/координаты предметов на входе политики.
- Рожок — бездонный 58 мм, 380 г (после обсуждения 500 г оставили 380 г), с 14.12
  **без пятки** (сначала с резиновой пяткой, затем убрали как упрощение);
  темпер — 58 мм, 294 г, ореховая рукоятка.
- Обычные демо: случайная поза рожка до первого кадра, без толчков, скорость ×1.
  Толчки и задержки — только отдельные стресс-тесты; визуализация толчков —
  сплошные 3D-стрелки в сцене MuJoCo, без подписей поверх stereo-кадров.
- Приёмка (`experiments/common/stable_protocol.py`, `protocol.json`): две независимые
  заранее зарегистрированные серии по 20 новых сцен (`seed ≥ 1.3e9`), минимум
  **18/20 в каждой**, без повторов и дообучения на тесте, с независимым replay
  и проверками геометрии. На 14.12 приёмка **не запускалась**.

## 2. Сессии pi-агента

| # | Время (MSK, +03) | Размер | Что происходило |
|---|---|---:|---|
| 1 | 12.12 17:25 – 14.12 07:49 | 114 МБ | Основная разработка 12–13.12 + два Ralph-цикла (`h2-night` 1–44, `h2-stable` 1–59) |
| 2 | 13.12 07:37 – 08:05 | 175 КБ | Вопросы про Dex3-1/H2: 33 тактильных точки, сенсоры, камеры (в т.ч. запястные) |
| 3 | 13.12 08:32 – 11:59 | 7,3 МБ | Переработка видео (раскладка, тачмапы, шрифты, полный стереокадр), изучение реальных камер H2 |
| 4 | 13.12 13:07 – 16:47 | 17,6 МБ | VLM-учитель через MCP (Pi + DeepSeek Flash), 4-ракурсный коллаж, новые модели рожка и темпера |
| 5 | 14.12 08:26 – 22:11 | 19,2 МБ | Продолжение после Ralph: refinery/repeat8, рожок без пятки, PPO, fisheye-камера, архитектура RGB-D, официальные приводы H2 |
| 6 | 14.12 15:48 – 17:37 | 14,4 МБ | Презентация: подбор и замена фото/видео, склейка роликов 06+07 |
| 7 | 14.12 17:20 | 27 КБ | «мяу» (без работ) |
| 8 | 14.12 22:08 – 23:25 | 2,2+ МБ | Рефакторинг: пакет `h2/`, раскладка `experiments/`, уборка `out/`, восстановление и синхронизация логов |

Время в логе далее — локальное московское (+03).

## 3. Хронология

### 12.12.2026, 17:25–23:10 — прототип, H2, WBC-Mjlab, честные политики

- **17:25–17:40.** Старт с идеи ретаргетинга реальной демонстрации. Собран прототип
  **Coforobo** на Unitree G1 в MuJoCo; скачаны модели кофемолки и La Marzocco
  (`coforobo/world/fetch.py`, `station.xml`), первые видео `out/comparison.mp4`, `out/equipment.jpg`.
- **17:52.** Полный цикл G1: установка рожка, нажатие кнопки, удержание над ковриком
  (`out/grind.mp4`).
- **18:08–18:19.** Переход на **Unitree H2** (официальный MJCF + артикулированные кисти
  из Menagerie) и перенос на **WBC-Mjlab**: зарегистрирована задача `Wbc-H2-Coffee`,
  `out/wbc_grind.mp4`.
- **18:50.** Imitation learning по датасету LeRobot/ Menagerie: `train_bc`, библиотека
  клипов, 6/6 на отложенных сценах (`out/bc_dk1_*`).
- **19:40.** Старт с пустых рук: захват рожка с коврика и полный цикл в WBC-Mjlab
  (`out/wbc_pickup_grind.mp4`).
- **20:30.** Зрение по RGB-D: собственная детекция рожка (`out/vision_pickup_grind.mp4`).
- **20:51.** Переход на **штатные стереокамеры H2 в голове** (`head_left`/`head_right`,
  `out/vision_eyes.mp4`).
- **21:50.** «Сделай всё честным»: обученная моторная политика вместо скриптов,
  `coforobo/policies/policy_data.py`, `coforobo/policies/train_stereo.py`, `coforobo/policies/train_motor.py`, `coforobo/policies/policy_warp.py`
  (`out/policy_pickup_grind.mp4`).
- **22:07.** Зрительно-моторная коррекция под физическим толчком + PPO:
  `coforobo/policies/train_feedback.py`, `coforobo/tests/test_feedback.py`, `out/feedback_pickup_grind.mp4`.
- **22:33–22:35.** Отказ от отдельного детектора в пользу **DINOv2 ViT-S/14**:
  `coforobo/perception/dino_encoder.py`, `coforobo/policies/train_dino.py`, `coforobo/policies/run_dino.py`, `out/dino_pickup_grind.mp4`.
- **23:05.** Пользователь уходит спать на 6 часов и просит Ralph-цикл. Запущена
  ночная смена `h2-night`, отчёт в `out/night/REPORT.md`.

### 12.12 23:11 – 13.12 04:48 — Ralph `h2-night` (итерации 1–44)

- Автономный цикл по `.ralph/h2-night.md` (44 итерации, `status: completed`).
- Результат: **DINOv2 + GRU потоковая политика** с коррекцией каждые 100 мс, абляции
  входа зрения, ранняя разгрузка кисти (observer), серия с сенсорами, перенос в
  WBC-Mjlab/Warp, сравнение парных сцен.
- Итог: `out/night/MORNING.md`, `out/night/REPORT.md`, `out/night/results.json`,
  видео `out/night/warp_stream_v1.mp4` и др.; архив запечатан
  `out/night/checksums.json` (1131 контрольная сумма).
- Ключевые числа из отчёта: MuJoCo push — DINO+GRU 111/111, покой 108/111;
  WBC-Mjlab push 3/6, покой 2/3; пик на вилке 11,60 Н за 20 мс; подъём 122,71 мм.
  Ограничение — контакт с вилкой (нормальная сила), это отдельный пример, не статистика.

### 13.12 07:19–10:00 — возвращение пользователя, тактильность, обратная связь, PPO v2

- Проверены 1131 контрольная сумма архива; разобраны неудачные Warp-прогоны.
- **CEM-поиск параметров регулятора** (`experiments/feedback/train.py`): первая серия
  на MuJoCo 3.11 `cem_1` — 0/9, вторая на MuJoCo 4.1 `cem_2` — 5/9; преимущества
  над `EARLY` нет. Экспортирована сцена `out/contact_rl/common/pickup_wbc.xml`.
- **Сессия 2 (07:37–08:05):** подтверждено, что используются H2 + Dex3-1-подобные
  кисти (G1 Menagerie, 7 DOF/кисть); 33 тактильные точки на кисть (66 всего);
  перечислены сенсоры H2 (q/dq/tau, 2 IMU и др.); после замечания пользователя
  найдено, что у H2 EDU с Dex3-1 бывают **запястные RGB-камеры**.
- **07:40.** Реализован тактильный суррогат Dex3-1 (`experiments/common/dex3.py`):
  проекция физических контактов на 33 ячейки; эксперимент `touch` в MuJoCo
  (`out/contact_rl/tactile_48362/touch.mp4`) и WBC (`out/contact_rl/94126_00/touch.mp4`),
  `experiments/feedback/FEEDBACK.md`, `report.py`, `tactile_trial.py`, `audit_touch.py`.
- **08:03.** Мультимодальная обратная связь H2: две IMU, моменты, скорости, тактильность;
  контроллер не читает позу плавающей базы из симулятора (`estimator.py`, `fusion.py`,
  `feedback_trial.py`, `feedback_warp.py`; `out/contact_rl/feedback/warp/feedback.mp4`).
- **08:31–08:32.** Масса рожка: обсудили 500 г, оставили 380 г; без взвешивания во
  время помола; запуск полноценного Residual PPO в MuJoCo и WBC-Mjlab
  (`ppo.py`, `ppo_warp.py`, `train_full.py`, `PPO.md`).
- **09:10–09:11.** Уточнение про вилку и порог 12 Н; по команде пользователя обучение
  остановлено, задача переделана в **Barista v2**: приоритеты — надёжный захват,
  подъём, размещение, удержание (`coforobo/world/barista.py`, `station.py`, `rollout.py`,
  `feedback_video.py`, `test_barista.py`).
- **09:52–11:29.** Адаптация к подвижной кофемолке и задержке пальцев, комбинированные
  возмущения (`out/contact_rl/combined_714825/...`), затем **Student 01** — обученная
  BC-политика (`student.py/data/net`, `check_student.py`, `student_warp_audit.py`,
  `STUDENT.md`), полный цикл в MuJoCo и WBC-Mjlab; далее **Transformer v3**
  (`attn_actor/net/data`, `train_attn.py`, `run_attn.py`, `TRANSFORMER.md`,
  `out/contact_rl/transformer_01/v3/...`).

### 13.12 08:32–11:59 — сессия 3: видео и камеры

- Полная переработка оформления видео (`coforobo/render/video_layout.py`, `coforobo/render/grind_video.py`,
  `coforobo/tests/test_video_layout.py`): убраны верхняя/нижняя панели; время и `x1` на главном
  ракурсе; подписи на английском; вид робота — половина высоты; внешний ракурс —
  окно 380×304 в правом нижнем углу поверх таза/талии; тачмапы в верхних углах
  вида робота; убраны графики сил; единая цветовая шкала 0–11 Н (кисть 0–44 Н),
  цифры окрашены; стереопара показывается целиком без обрезки; перерендерены
  `out/replays/*`.
- Изучены реальные камеры H2: широкоугольная бинокулярная на голове; в симуляции
  на тот момент 544×448 на глаз, база 60 мм, вертикальный FOV 114,9°.

### 13.12 13:07–16:47 — сессия 4: VLM-учитель (MCP) и новые инструменты

- Реализован MCP-сервер для VLM-учителя (`mcp_flow/server.py`, `episode.py`, `hand.py`,
  `launch.py`, `coforobo/render/replay.py`, `compute.py`, `views.py`, `README.md`,
  `docs/mcp-flow-teacher.md`): стереозрение, тактильность, управление кистями/пальцами,
  предпросмотр, рестарты, запись траекторий и диалогов.
- Проверка на DeepSeek Flash: первая попытка неудачна, попытки 2–3 успешны
  (подъём 129 и 134 мм, удержание 1,8–1,95 с).
- Убраны CV-подсказки `candidates`; добавлены управляемая внешняя камера, оси с
  делениями 10 мм, координаты/углы рожка (без точек захвата), коллаж 4 ракурсов
  1120×800 (A сверху, B обзор, C сбоку, D вдоль ручки), улучшенные оси в B/D.
- Новые реалистичные модели: бездонный рожок 58 мм (`mcp_flow/portafilter.py`, Yozcoffee +
  ручка La Marzocco GS3, перфорированная корзина) и темпер 58 мм / 294 г
  (`mcp_flow/tamper.py`, EDO Barista 615753, орех + сталь); изображения в `docs/`.

### 13.12 13:00–23:34 — продолжение основной сессии 1 (сессии 1 turns 30–59)

- **13:00–13:57.** Эксперименты с захватом «на ладонь» (`palm.py`, `palm_01/wrap_713842`),
  рандомизация позы рожка до первого кадра, демо ×1 без замедления; вывод — оставить
  исходный захват и развивать подхват пальцами; **Grip PPO 01** (`grip_ppo.py`,
  `grip_env.py`, `grip_video.py`, `GRIP_PPO.md`, `out/contact_rl/grasp_ppo_01/`).
- **14:24.** **Joint PPO 01** — совместные поправки обеих рук и кистей, полный цикл
  (`joint_policy.py`, `train_joint.py`, `run_joint.py`, `JOINT_PPO.md`,
  `out/contact_rl/joint_ppo_01/`).
- **16:01–16:46.** Толчки корпуса, головы, рук и рожка; быстрый контур 500 Гц
  (`reflex.py`, `fit_reflex.py`, `train_reflex.py`, `check_push.py`, `REFLEX.md`,
  `out/contact_rl/reflex_01/`); исправлен рендер кофе в стереокадрах; 3D-стрелки
  толчков без подписей, сплошные, с затуханием 2 с (`push_video.py`, `upper_01/`).
- **17:26–18:14.** Переход на новые модели рожка/тем пера; изучение реального
  темпирования; **Puck-3** — темпер входит в корзину, неравномерное уплотнение,
  обученное определение конца темпирования (`powder.py`, `tamp_scene.py`,
  `out/contact_rl/puck_01/seat_854221_learned/`).
- **18:57–19:04.** Поставлена цель «весь процесс обученный» (`docs/важное сообщение.md`);
  проверка геометрии показала, что тэмпер не схвачен и у рожка ошибки геометрии —
  исправлены коллизии/захваты (`PROFILES.md`, `out/contact_rl/profiles_01/`).
- **19:46–21:23.** **Barista Cell 3.2** — подготовка среды, Domain Randomization,
  первый верифицированный IL-датасет (`cell*.py`, `bed.py`, `CELL.md`,
  `out/contact_rl/barista3_01/`, `audit_cell.py`); проверка реального темпирования
  (`TAMP_REVIEW.md`, `review_tamp.py`), исправление через **Palm Press 2**
  (`press_cell.py`, `palm_press.py`, `check_tamp_fix.py`, `TAMP.md`, `PALM_PRESS.md`,
  `out/contact_rl/tamp_fix_01/`); новая открытая вилка `open-fork-2`
  (`grinder_fork.py`, `FORK.md`, `fork_01/`); **Held Press** — рожок не отпускают
  левой рукой во время темпирования (`held_press.py`, `HELD_PRESS.md`, `hold_01/`).
- **22:03–22:39.** Пространственный учитель Astra (`spatial_*.py`, `mcp_flow/SPATIAL.md`,
  `out/contact_rl/spatial_01/`), сравнение с IK-учителем; парные тесты зрения и
  коррекции захвата (`paired_*.py`, `PAIRED.md`, `out/contact_rl/paired_01/`).
- **23:11–23:34.** Непрерывная политика захвата вместо выбора из 16 траекторий
  (`continuous*.py`, `stream_examples.py`, `stream_sight.py`, `train_continuous.py`,
  `cycle_transformer.py`, `CONTINUOUS.md`, `out/contact_rl/stream_bc_01/`);
  три отдельных эксперимента: непрерывный захват, быстрый рефлекс, общий BC.

### 14.12 00:27–07:49 — Ralph `h2-stable` (итерации 1–59)

- Старт по запросу «не останавливайся, пока не добьёшься хорошего стабильного
  результата без читинга и прочего»; протокол `stable_protocol.py`,
  `out/contact_rl/stable_01/protocol.json`, подробный журнал
  `experiments/stable/STABLE_LOG.md` (итерации 1–49) и `.ralph/h2-stable.md`
  (1–58; state.json: `iteration: 59`, `status: stopped`).
- Основные вехи: синтетические данные и `field1..field9`, `wrist4..wrist7`,
  `compress/fine/refined`, DAgger-коррекции, удержание левой руки, оценка
  `stable_score`/`stable_review`, проверки FCL/libigl; первый подтверждённый
  автономный цикл `tuned1` (seed 17291101, 60 018 шагов, 82–85 Н, без потери
  хвата и пересечений), затем серии `refinery0/1`, `repeat8`, `refindicator`,
  `heelpilot` и др. Многие ранние «успехи» отзывались плотными проверками
  геометрии/зазоров.
- Итог к 07:49: `bothplus1` (griptime3 + open3 + palmnet2) — 4/4 в `refinery1`;
  `openplus1` — 2/4 физически / 1/4 после проверок; `repeat8` — 3 физических
  кандидата, 3 принято скринингом; официальная приёмка 18/20 × 2 не начиналась.
- Из чата 14.12 07:38: пользователь напомнил, что конечная цель — оптимизация
  через RL (свобода политик, скорость, плавность, надёжность, точность) и что
  можно использовать Modal; это перешло в следующую сессию.

### 14.12 08:26–22:11 — сессия 5: после Ralph (главные изменения)

- **08:39.** Ralph остановлен (больше не используется). Сверены результаты
  `refinery`: `bothplus1` — **4/4** полных проверенных цикла (60 031 мс, 82,71 Н,
  ошибка replay 0), `openplus1` — 2/4 физически / 1/4 после плотных проверок.
  На 8 новых сценах (`repeat8`): помол/подъём 8/8, полный цикл 3/8, касание обода
  4/8, потеря опоры пятки 1/8; три кандидата прошли независимый аудит (в
  `repeat8_screened.json`: `physical: 3, accepted: 3`). Отмечено: жёсткие проверки
  фаланг с шагом 1 мс, 221 тест MuJoCo + 41 WBC, Ruff и lock-файлы в порядке;
  обновлён `experiments/REFINERY.md`. Приёмка 18/20 не начата.
- **09:20–09:35.** По запросу «уберём пятку у рожка» сделана версия **без пятки**:
  визуально и физически, масса 380 г, рожок лежит на краю корзины и рукояти
  (~9,2°), левая рука должна сама удерживать его горизонтально
  (`bare.py`, `bare_score.py`, `run_bare.py`, `BARE.md`, `BARE_GRIND.md`,
  `out/contact_rl/bare_01/geometry1/comparison.jpg`). Затем — автономные попытки
  подъёма/выравнивания/переноса/помола/возврата без пятки (`bare_turn.py`,
  `bare_finish_teacher.py`, `bare_rollin.py`, `audit_bare.py`,
  `out/contact_rl/bare_01/turn_landing.mp4`); полного стабильного цикла ещё нет.
- **12:06–12:54.** На вопрос «ты всё ещё не делал RL?» — на новой геометрии
  полноценного RL ещё не было (BC/DAgger/Transformer/сенсорная обратная связь);
  по команде «делай» запущен PPO на рожке без пятки (`bare_ppo*.py`,
  `bare_fast.py`, `bare_residual.py`, `train_bare_ppo.py`, `train_bare_fast.py`,
  `warp_bare_ppo.py`, `audit_bare_ppo.py`, `check_bare_ppo.py`). На 4 новых сценах
  обе версии дошли до укладки 4/4; с PPO минимальная нагрузка слабейшего пальца
  выросла во всех 4 парах, но под толчками 4/16 против 5/16 — перенос пользы
  обратной связи не доказан. Продолжена проверка быстрого PPO и Warp-пилота.
- **13:01–13:04.** Пользователь предложил `wbc-mjlab-extension-h2`; репозиторий
  склонирован в `/tmp/wbc-h2-ext`: там реалистичная модель приводов H2 и обучение
  баланса, но нет Dex3/манипуляций — как готовое решение не подошло. Пользователь
  исправил данные камер: у H2/H2 EDU голова — бинокулярная стереокамера
  **2064×1552, 30 fps, 12 бит RAW, глобальный затвор**; камера в симуляции
  переделана под fisheye H2 (`fisheye.py`, `FISHEYE.md`, `fisheye_sight.py`,
  `fisheye_vision.py`, `fisheye_preview.py`, `fisheye_reobserve.py`,
  `out/contact_rl/fisheye_01/`, `fisheye_02/`); зрение и BC переобучены — укладка
  3/4 на новых сценах, старые результаты и PPO объявлены историческими.
- **14:23–14:39.** Разобран текущий Transformer: на входе 15 лагов истории
  «датчики + свои команды» (~4,2 с) и 8 чисел CNN лампы, DINO-позиция идёт мимо
  трансформера. Пользователь потребовал убрать CNN, использовать сведённый
  стереокадр + карту глубины и переписать архитектуру; создан
  `experiments/ARCHITECTURE_V2.md` (иерархическая политика с памятью, не чистый
  ACT); обсуждены SGBM и стереосети, Z = f·B/disparity; подключён Modal
  (`modal.txt`), решения записаны в раздел 6 плана.
- **14:39–16:54.** Реализация этапа 0: `stereo_rgbd.py`, `stereo_bench.py`,
  `experiments/perception/modal_apps/stereo_nets.py` — ректификация fisheye в pinhole 608×448,
  f = 380,5 px, база 60 мм, 12-бит; проверены приводы из расширения на
  записанных командах (`v3_drives_probe.py`, `drives.py`). Этап 1:
  RGB-D энкодер (`rgbd_encoder.py`, `v3_probe_data.py`, `v3_probe_train.py`,
  `v3_probe_traj.py`); первая проба оказалась вырожденной (разброс рожка ~8 мм,
  ошибка 10,2 мм против 11 мм у среднего), на движущемся рожке получены
  осмысленные цифры, но критерий 3 мм не выполнен.
- **18:38.** Честная оценка направления: для быстрых 18/20 текущий путь
  сомнителен; физически честная среда, реалистичная камера, аудиты и baseline
  полезны, но архитектура V2 пока не подтверждена экспериментом.
- **18:40–19:11.** Ресёрч реальных приводов H2: PMSM с планетарным редуктором,
  официальные источники Unitree — `unitree_mujoco` (лимиты моментов, armature 0.01,
  damping 0.05, frictionloss 0.2) и `unitree_rl_lab` `UNITREE_H2_CFG` (ноги 200/4,
  пояс 150/3, руки 40/2, запястья 20/1, голова 30/1 и др.). Создан
  `drives.py` с официальной таблицей (`test_drives.py`), в `v3_drives_probe.py`
  проверка на записанных командах. По команде пользователя оставлен один режим —
  официальный RL-конфиг Unitree (режим `sdk` удалён).

### 14.12 15:48–17:37 — сессия 6: презентация

- Подобраны 11 фото и 6 видео со свободными лицензиями (Wikimedia Commons и др.),
  скачаны в `media/`, вставлены в `docs/презентация.md` через `![]()`;
  `media/CREDITS.md`.
- По замечаниям пользователя материалы заменены (Pexels — через встроенный
  браузер), комментарии удалены; видео 06 и 07 склеены в
  `media/06_lock_and_extraction.webm` (23,6 с, 1080p), ссылка в презентации
  обновлена.

### 14.12 22:08–23:25 — сессия 8: рефакторинг репозитория и восстановление лога

- **Пакет `h2/` (`coforobo-h2`)** — переиспользуемый слой робота без mjlab/torch:
  `drives.py` (единый источник официальных приводов для MuJoCo и mjlab),
  `model.py` (`spec`, `load`, `pd_gains`), `params.py`, `resources.py`,
  `assembly.py` (сборка плавающей базы H2 + Dex3-1 + стереокамер `head_left/right`),
  `stereo.py` (numpy-стереогеометрия и `capture/project/on_plane`), `proprio.py`
  (31+14 суставов SDK2 PR, `imu_offsets`, `instrument`, `SensorBus`, `Packet`).
  Ассеты H2 и донора кистей G1 перенесены в `h2/src/coforobo_h2/assets/`;
  `data/h2` и hand-STL в `data/g1` — symlink'и для совместимости; `coforobo/world/fetch.py`
  обновлён; `wbc/src/coforobo_wbc/register.py` использует `h2_model.spec` и
  `pd_gains`; `coforobo/policies/policy_warp.py` и `experiments` — `h2_model.load`. Пакет подключён
  в `pyproject.toml` root/wbc/accel (path editable).
- **`experiments/` разложен по экспериментным папкам** (379 модулей + 26 доков):
  `common/`, `bare/`, `tamping/`, `feedback/`, `grip/`, `ppo/`, `transformer/`,
  `spatial/`, `continuous/`, `stable/`, `paired/`, `perception/`. В корне
  остались только `__init__.py` и `README.md`; импорты (1735 шт.), ссылки,
  команды в `Makefile`, `mcp_flow/`, доках и `replication_audit` обновлены; `ROOT` в
  `policy.py`/`progress.py` поправлен под новую глубину.
- **`contact_rl/` переименован в `experiments/`** (по предложению пользователя): все импорты, команды, доки, Makefile, `.ralph` и STABLE_LOG обновлены; каталог артефактов `out/contact_rl/` оставлен как есть, чтобы не ломать 573 архивных JSON-манифеста с зашитыми путями.
- **`out/` прибран**: 136 файлов из корня разложены по `cycle/`, `pickup/`,
  `policy/`, `dino/`, `feedback/`, `vision/`, `wbc/`, `retry/`, `bc/`, `live/`;
  `out/g1` → `out/g1/cycle`; запечатанные evidence-файлы (`out/pickup.xml`,
  `out/wbc_pickup_h2.xml`, `out/wbc_holder.xml`, `out/wbc_station.xml`,
  `out/dino_chunks.pt`, `out/dino_history.npy`, `out/dino_run.npz`,
  `out/policy_referee.npz`) оставлены на месте, их хэши сверены с
  `out/night/checksums.json`. В `out/contact_rl/` 20 лежавших в корне файлов
  разнесены по папкам (`common/pickup_wbc*.xml`, `feedback/results.json`,
  `feedback/adaptation_0*.json`, логи — в каталоги своих экспериментов).
  Пути в коде/доках/Makefile обновлены, `meshdir` перенесённых MJCF и
  генераторов исправлен; большие папки `out/contact_rl/*` не двигались из-за
  573 JSON-манифестов с зашитыми путями/хэшами.
- **Проверки:** `h2/tests` 12/12, `wbc/tests` 12/12, `experiments` все 28 тестовых
  модулей прошли; отдельные наборы — 109 тестов; `compileall` и Ruff по
  затронутым файлам чисты; все XML грузятся; `uv lock --check` для root/wbc/accel
  и хэши sealed evidence совпадают.
- **Статус-логи и восстановленный журнал:** обнаружено, что `.ralph/h2-stable.md`
  отставал (последняя запись `Iteration 58 — 07:31`, state.json `stopped` в 08:40),
  а `experiments/stable/STABLE_LOG.md` был доведён только до итерации 49.
  1. По всем чатам pi-агента (8 сессий, включая не-ralph) восстановлен
     `docs/status-log.md` — этот файл.
  2. `.ralph/h2-stable.md` синхронизирован: обновлены пути под новую раскладку,
     дописана `Iteration 59 — 08:39 +03` (refinery/repeat8), добавлен раздел
     «После остановки Ralph» и «Текущее состояние на 23:25»; `state.json` уже
     отражает `stopped`, `iteration: 59`.
  3. `experiments/stable/STABLE_LOG.md` синхронизирован: перенесены итерации
     50–58 из Ralph-лога, добавлена итерация 59, раздел после остановки Ralph и
     текущее состояние; относительные ссылки на `out/` исправлены на `../../out/`.

## 4. Фактический статус на 14.12.2026 (после всех работ)

- **Полный автономный цикл:** последний подтверждённый кандидат — `bothplus1`
  (`field9 + wrist7 + griptime3 + open3 + palmnet2`): в `refinery1` 4/4 полных
  проверенных цикла на новых seed `17743000..3`; на `repeat8` — 3/3 принятых
  физических кандидата (`pending=0`); у `openplus1` — 2/4 физически / 1/4 после
  проверок. Ранее найденные дефекты: касание `tamper_base` об обод (`refinery0_1`),
  потеря хвата/опоры (`refinery0_0`, `refinery0_3` по зазору 0.251 мм).
- **Официальная приёмка 18/20 × 2:** не запускалась; текущая повторяемость
  недостаточна; `Final Verification: Пока нет`.
- **Новая геометрия без пятки:** обучены BC/DAgger/Transformer и PPO
  (`bare_ppo`), но полного стабильного цикла и переноса сенсорной пользы под
  толчками пока нет; результаты 12–13.12 относятся к старой геометрии с пяткой.
- **Камера fisheye H2** (2064×1552, 30 fps, 12 бит): реализована
  (`experiments/perception/fisheye.py`), зрение/BC переобучены (укладка 3/4);
  старые веса/PPO на старой камере — исторические.
- **Архитектура V2 (RGB-D + иерархическая память):** этап 0 (стереоглубина)
  готов, этап 1 (RGB-D энкодер) не достиг критерия 3 мм; план и решения — в
  `experiments/common/ARCHITECTURE_V2.md`.
- **Приводы:** единая официальная таблица Unitree H2 (`coforobo_h2.drives`),
  используется и в MuJoCo, и в mjlab; старые архивы `out/night` не пересчитывались.
- **Диск:** `out/` занимает ~95 ГБ (95% занятости), основная часть —
  `out/contact_rl/stable_01` (46 ГБ) и другие крупные серии.

## 5. Синхронизация логов (выполнена 14.12 23:25 +03)

- `.ralph/h2-stable.md`: обновлены пути (`experiments/<group>/...`,
  `experiments/stable/STABLE_LOG.md`), добавлена `Iteration 59 — 08:39 +03`
  (итоги refinery/repeat8, остановка Ralph), разделы «После остановки Ralph» и
  «Текущее состояние на 23:25».
- `.ralph/h2-stable.state.json`: уже актуален — `status: "stopped"`,
  `active: false`, `iteration: 59`; Ralph не возобновлялся.
- `experiments/stable/STABLE_LOG.md`: добавлены итерации 50–58 (из
  `.ralph/h2-stable.md`), итерация 59, итоги после остановки Ralph и текущее
  состояние; ссылки на `out/` поправлены под новую глубину файла.
- `docs/status-log.md` (этот файл): полная хронология по 8 сессиям pi-агента и
  актуальный статус на 23:25.
- Артефакты 08:40–09:35 (`out/contact_rl/stable_01/{repeat8_plan,repeat8_review,repeat8_screened,refinery0/1,refindicator*,heelpilot*}`)
  теперь отражены в логах, а не только лежат на диске.
- Исторические команды из старых записей `.ralph`/логов, где модули указаны
  по-старому (`experiments.<module>`), после рефакторинга нужно запускать по
  новым путям `experiments/<group>/<module>.py`; архивные скрипты под
  `out/contact_rl/**` мы не переписывали.

## 6. Ключевые документы и артефакты

- Документация экспериментов: `experiments/README.md` (индекс),
  `experiments/bare/BARE.md`, `experiments/tamping/{TAMP,TAMP_REVIEW,CELL,PUCK,HELD_PRESS,PALM_PRESS,FORK,PROFILES}.md`,
  `experiments/feedback/{FEEDBACK,REFLEX,ADAPTATION}.md`,
  `experiments/ppo/{PPO,JOINT_PPO,GRIP_PPO}.md`,
  `experiments/transformer/{STUDENT,TRANSFORMER}.md`,
  `experiments/continuous/CONTINUOUS.md`, `experiments/stable/{STABLE_LOG,REFINERY}.md`,
  `experiments/paired/{PAIRED,PALM}.md`, `experiments/perception/FISHEYE.md`,
  `experiments/common/ARCHITECTURE_V2.md`, `mcp_flow/SPATIAL.md`, `docs/mcp-flow-teacher.md`.
- Итоги ночной смены: `out/night/MORNING.md`, `out/night/REPORT.md`,
  `out/night/results.json`, `out/night/checksums.json`.
- Текущий Ralph-протокол: `experiments/common/stable_protocol.py`,
  `out/contact_rl/stable_01/protocol.json`, `.ralph/h2-stable.md`,
  `.ralph/h2-night.md`.
- Пакет робота: `h2/README.md`, `h2/src/coforobo_h2/{drives,model,assembly,stereo,proprio,params,resources}.py`,
  `h2/tests/test_h2_extension.py`.
- Презентация: `docs/презентация.md`, `media/`, `media/CREDITS.md`.
