# Источники медиа

| Файл | Оригинал | Автор | Лицензия |
|---|---|---|---|
| 02_espresso_machine_cafe.jpg | [Espresso machine in café.jpg](https://commons.wikimedia.org/wiki/File:Espresso_machine_in_caf%C3%A9.jpg) | Wikimedia Commons | CC BY-SA 4.0 |
| 03_grinder.jpg | [Pexels 11712562](https://www.pexels.com/photo/11712562/) | Vitaly Gorbachev | Pexels License |
| 03_grinding.webm (0–10.5 с) | [Pexels 4498419](https://www.pexels.com/video/4498419/) | Antoni Shkraba | Pexels License |
| 04_portafilter_ground_coffee.jpg | [Just before tamping coffee.jpg](https://commons.wikimedia.org/wiki/File:Just_before_tamping_coffee.jpg) | Wikimedia Commons | CC BY-SA 2.0 |
| 05_tamping.jpg | [Tamper Kopi.jpg](https://commons.wikimedia.org/wiki/File:Tamper_Kopi.jpg) | Wikimedia Commons | CC BY-SA 4.0 |
| 05_tamping.webm | [Pexels 7487681](https://www.pexels.com/video/7487681/) | Los Muertos Crew | Pexels License |
| 06_lock_and_extraction.webm (0.4–24 с) | [Pexels 36830549](https://www.pexels.com/video/36830549/) | Yasin Onuş | Pexels License |

Видео обрезаны и перекодированы в VP9/WebM без звука. Pexels License не требует атрибуции, CC BY-SA требует.

`07_h2_grasp_pov.webm` — вид от первого лица с тактильными картами обеих кистей. Рендер для презентации: `MUJOCO_GL=egl .venv/bin/python -m experiments.eval.demo_video out/contact_rl/bare_01/turn2_official out/replays/grasp_pov.webm --duration-ms 8000 --first-person`.

`07_h2_grasp.webm` — те же первые 8 секунд демонстрации `turn2_official` в MuJoCo (25 кадров/с, ×1). Повторный рендер: `make replay-videos DURATION_MS=8000 VIDEO=out/replays/grasp.webm`. Без ограничения длительности команда рендерит весь эпизод. Другую запись BareStation с `world.npz`, `packets.npz` и `initial.json` можно указать через `DEMO=путь/к/эпизоду`.

`06_cafe_cycle.webm` (50 кадров/с) и `06_cafe_spills.webm` (25 кадров/с) — иллюстрации для презентации на общей модели кофе `hybrid-1` из `BareStation` (seed 17876001). Траектории инструментов и включение кофемолки заданы для съёмки, робота в кадре нет. Это не испытания автономной политики.

В первом ролике слой перераспределяется по ускорениям холдера, а при темперовке оседает от контакта со стальным основанием в MuJoCo. Во втором та же модель рассчитывает высыпание при перевороте и промах мимо корзины. Свободный полёт и оседание на поверхностях приближённые, отдельные крупинки кофе не моделируются.

Повторный рендер из корня проекта в новые файлы:

```sh
MUJOCO_GL=egl .venv/bin/python -m experiments.eval.cafe_scene cycle out/cafe_cycle.webm
MUJOCO_GL=egl .venv/bin/python -m experiments.eval.cafe_scene spills out/cafe_spills.webm
```

`media/replays/` — архивные записи симуляции. В панелях RGB-D сохранено изображение с левой камеры, а для той же позы и момента съёмки отрисована глубина MuJoCo. Во всех роликах шкала фиксирована (0,2–1,2 м); глубина симулятора используется только для визуализации.

`08_pi_agent_view.jpg` — что получает pi-agent через MCP: коллаж четырёх внешних ракурсов A–D (784×560) и левый глаз H2 (544×448) в момент t = 8.0 с свободного захода seed 17876030. Взяты фактические PNG из `out/contact_rl/bare_mcp_free_03/seed_17876030/`. Коллаж показывает `InspectionCamera` из `mcp_flow/views.py`; подписи осей — абсолютные координаты станции в мм.

`08_pi_agent_run.webm` (25 кадров/с, симуляция ×2) — коллаж из того же формата на ветке `b018` захода seed 17876030: захват рожка, выравнивание, посадка на вилку, помол, перенос, распределение и опускание корзины на коврик (0–47,02 с). В паузах кадр замирает, а в нижней строке кратко написаны наблюдение и решение агента из `actions[].reason` ветки. Ветка была отброшена после ошибки захвата темпера на 47,6 с; темперовка в ролик не входит. Рендер: `MUJOCO_GL=egl .venv/bin/python -m experiments.eval.presentation_media view out/contact_rl/bare_mcp_free_03/seed_17876030 media` и `... run out/contact_rl/bare_mcp_free_03/seed_17876030 media`.

`09_h2_rgb.jpg`, `09_depth_sgbm.jpg`, `09_depth_las2_h.jpg`, `09_depth_gt.jpg` — исходный кадр левой камеры H2 544×448 в начальной позе seed 17876030, где виден прозрачный бункер кофемолки: RGB, глубина классическим SGBM (block 5, 3-way, `preFilterCap=63`, `P1/P2=8·3·b²/32·3·b²`, `disp12MaxDiff=1`, `uniquenessRatio=10`, `speckleWindowSize=100`, `speckleRange=32`, LR-консистентность), глубина замороженной LAS2-H с LR-маской и ground truth — depth-буфер MuJoCo камеры `head_left` для того же момента. Все карты глубины показаны в фиксированной шкале 0,2–1,2 м (turbo, горячее — ближе, чёрный — невалидно); ground truth использован только для сравнения и визуализации. Повторная генерация: `MUJOCO_GL=egl .venv/bin/python -m experiments.eval.presentation_media initial out/contact_rl/bare_mcp_free_03/seed_17876030 out/contact_rl/v3_01/initial_hopper media`; LAS2-H для пары `out/contact_rl/v3_01/initial_hopper/frames.npz` получен: `~/.local/bin/modal run experiments/probes/modal_apps/lite_stereo.py --frames out/contact_rl/v3_01/initial_hopper/frames.npz --margin 0 --sizes h`.
