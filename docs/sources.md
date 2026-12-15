# Источники моделей и записей

## Tamper

[Генератор темпера](../mcp_flow/tamper.py) · [сцена](tamper.jpg) · [генератор](../mcp_flow/tamper.py).

Прототип — [EDO Barista 615753, Paul Pratt](https://edobarista.com/en/product/88-espresso-tamper-in-walnut-wood-with-58mm-s-steel-flat-base). По карточке производителя: плоское основание из нержавеющей стали Ø58 мм, ореховая ручка, общая высота 86 мм, масса 294 г. Собственная модель вращения по фотографии и указанным размерам, не заводская CAD-сборка. Профиль рукоятки и распределение массы приближённые, отдельная подставка не используется. Экспорт в метрах (Y вверх): `.venv/bin/python -m mcp_flow.tamper`.

## Bottomless

[Генератор модели](../mcp_flow/portafilter.py) · [вид сверху и снизу](bottomless.jpg) · [генератор](../mcp_flow/portafilter.py).

- Ручка, торцевые скругления и шейка взяты из [La Marzocco Home GS3 Espresso Machine](https://sketchfab.com/3d-models/la-marzocco-home-gs3-espresso-machine-59efee4d73ee415198eba03e0704d3f8) автора [mvmvsvn](https://sketchfab.com/mvmvsvn), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Оригинал — [GLB из Objaverse](https://huggingface.co/datasets/allenai/objaverse/resolve/d77892b9b88fbd7967754d6f022fe8fe2bec15a9/glbs/000-003/59efee4d73ee415198eba03e0704d3f8.glb). Рукоятка выровнена, изменены длина, цвет и расположение. Исходная сплошная головка не используется. Производная GLB — CC BY 4.0.
- Ориентир по типоразмеру — [Yozcoffee 58 mm E61 Bottomless](https://yozcoffee.com/products/58mm-e61-bottomless-portafilter-woodgrain). Это **не заводской CAD** Yozcoffee или La Marzocco. Кольцо с ушками, корзина с внутренним диаметром 58 мм, перфорированный фильтр и ножка спроектированы для симуляции. Общая длина по оси около 230 мм, размах ушек 82 мм. Отдельные части GLB в MuJoCo закреплены на одном теле, извлечение корзины и движение жидкости не моделируются.
- Перфорация геометрическая, для контактов дно корзины заменено тонким диском, стенки — кольцом из 24 сегментов. Для ручки, шейки и опоры используются выпуклые оболочки. Низ фильтра и ножки расположен на 26 мм ниже начала координат корзины. Масса 380 г, инерция и трение ручки сохранены из прежней сцены, не измерены на реальном изделии.
- Экспорт: `.venv/bin/python -m mcp_flow.portafilter` из корня. GLB в метрах, Y вверх, в MuJoCo Z вверх. Для обучения не смешивать старые и новые записи без учёта версии модели.

## Зрительный энкодер DINOv2

- Meta AI / FAIR, [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193), Oquab et al.
- [Официальный репозиторий](https://github.com/facebookresearch/dinov2) · [Apache License 2.0](https://github.com/facebookresearch/dinov2/blob/main/LICENSE).
- Используется обычный [ViT-S/14 без register-токенов](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth), не XRay-DINO или Cell-DINO.
- SHA-256: `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`. Веса загружаются в `data/dino/`, проверяются до чтения `torch.load(weights_only=True)`. Удалённый код через torch.hub не запускается.
- Данные стереопар и действий H2 для дистилляции получены в локальной симуляции. От [ACT](https://arxiv.org/abs/2304.13705) заимствована идея предсказания блоков действий, не код, веса или точная архитектура.

## Источник обучения: DK1

[apaszynska/portafilter-regrasp-v6-slow-sticker-merged-remapped-clean](https://huggingface.co/datasets/apaszynska/portafilter-regrasp-v6-slow-sticker-merged-remapped-clean/tree/ae336a838710b81f7bf83c2b2c4e1ce0da8f7fa7)
(LeRobot v3, Apache-2.0). 221 запись, 30 Гц. Взяты эпизоды 0–8 из первого файла
камеры 0. Не считаем склейки и другие версии v2–v6 независимыми записями.

Для каждого эпизода выбрали интервал, когда левый захват уже закрыт, правый открыт.
Разметили обод корзины, оценили оптический поток между отметками. Для эпизодов 1–8
на одной дополнительной отметке каждого эпизода ошибка в среднем 1,54 пикселя,
максимум 3,46. Это выборочная проверка координат в изображении, не метрика 3D.
См. [треки](../out/cycle/dk1_tracks.jpg), `demonstrations.py` и `track.py`.

В исходнике нет необходимого нажатия кнопки второй рукой. От DK1 переносится
только движение к кофемолке, остальные фазы синтезирует контроллер H2.

> Видеофайлы DK1 (`data/camera0.mp4`, `data/camera0.prefix.mp4`) и кэш BARISTA
> (`data/barista/`, включая `.mp4`) локально не хранятся. Исходные файлы:
> [`data/chunk-000/file-000.parquet`](https://huggingface.co/datasets/apaszynska/portafilter-regrasp-v6-slow-sticker-merged-remapped-clean/resolve/ae336a838710b81f7bf83c2b2c4e1ce0da8f7fa7/data/chunk-000/file-000.parquet)
> и [`videos/observation.images.camera_0/chunk-000/file-000.mp4`](https://huggingface.co/datasets/apaszynska/portafilter-regrasp-v6-slow-sticker-merged-remapped-clean/resolve/ae336a838710b81f7bf83c2b2c4e1ce0da8f7fa7/videos/observation.images.camera_0/chunk-000/file-000.mp4);
> в репозитории остаются только ссылки на первоисточники и производная разметка/треки.

## Человеческие демонстрации: отдельно от обучения

[BARISTA, ramblr](https://huggingface.co/datasets/ramblr/BARISTA/tree/236cfba2f05b7dec6177cbf2179e6beaf2aafec9),
Patrick Knab и соавторы, [статья](https://arxiv.org/abs/2605.12074),
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
[barista.csv](../coforobo/world/barista.csv) — производный индекс интервалов из исходных аннотаций:
отношение `portafilter under coffee mill`, номера кадров с нуля. Найдено 16
интервалов в 15 видео. 11 видео train (12 отрезков), 4 test. Для поиска использованы
категории и отношения в JSON; сами видео просмотрены выборочно.

`make barista` необязателен. Скачивает аннотации из train, по двум секундам
вокруг каждого интервала извлекает центры 2D рамок рожка и кофемолки и их разность
в единицах ширины кофемолки. Пропуски не заполняются. Результат в `data/barista/`:
`frame`, `fps`, `boxes` (рожок, кофемолка; x,y,w,h), `relative_xy`, `under`.
Загружаются также два просмотренных видео:

| Запись | Рожок под кофемолкой | Метка Press button |
|---|---:|---:|
| [iPhone 16 Pro](https://huggingface.co/datasets/ramblr/BARISTA/tree/main/70248c4a-b13e-467b-aed8-aaf326ec7a4b) | 189–253 | 410–456 |
| [RayBan Meta 3](https://huggingface.co/datasets/ramblr/BARISTA/tree/main/019cf692-bf72-764d-83a3-4cbf391452c5) | 162–233 | 473–509 |

На этих видео кнопка относится к **кофеварке**, а не к кофемолке. Съёмка от первого
лица, камера движется. Это материал для анализа подхода и извлечения, не готовые
команды H2. Аннотации и видео BARISTA не попадают в PPO, BC или контрольную выборку.

## Отсеянные кандидаты

- [bi-yam-grind-coffee-1](https://huggingface.co/datasets/gpriess/bi-yam-grind-coffee-1):
  в метаданных одна демонстрация ручной кофемолки.
- [so-101-press-the-button-1](https://huggingface.co/datasets/apaszynska/so-101-press-the-button-1):
  50 эпизодов, на проверенных кадрах другая машина со стаканом, без рожка.
- [yam-espresso](https://huggingface.co/datasets/robots123/yam-espresso): задача
  `fold napkins`, несмотря на название.
- [Cokkiri Robo Barista](https://huggingface.co/datasets/LeRobot-worldwide-hackathon/202-cokkiri-robo-barista-vla-dataset):
  по метаданным переливание воды из бутылки и крышка для стакана.
