# WBC-база: mjlab + wbc-mjlab (15.12.2026)

Решение: базовый стек — `mjlab`, а `wbc-mjlab` используется как WBC-надстройка поверх него. Не форкать и не вендорить ни `mjlab`, ни `wbc-mjlab`; своя логика остаётся в `wbc/src/coforobo_wbc`, физика/учитель/аудиты — в нативном MuJoCo (`h2/` + `coforobo/`).

## Почему не «или-или»

- `wbc-mjlab` зависит от `mjlab>=1.6.0` и регистрируется через штатный `mjlab.tasks` entry point; это не отдельный движок.
- Наша задача — whole-body tracking/баланс для H2, то есть ровно профиль `wbc-mjlab`: общий MDP трекинга, RSI, assistive wrench, reference-residual actions, policy-only ONNX и параметры деплоя.
- `h2/` — общий слой робота; `wbc/src/coforobo_wbc/register.py` уже подключает H2 как внешнее расширение (`register_wbc_extension`), без правок upstream.
- Нативный MuJoCo остаётся для учителя, контактной физики рожка/темпа/кофе, аудитов и v3-политики; `wbc-mjlab` нужен только для WBC-этапа и обучения балансу/трекингу.

## Что зафиксировано

1. **Версии upstream** — `wbc/pyproject.toml`:
   - `mjlab==1.6.1`
   - `wbc-mjlab==0.0.6`
   - `warp-lang==1.14.0`
   - `wbc/uv.lock` обновлён и проверяется `uv lock --project wbc --check`.
2. **Граница совместимости** — `wbc/src/coforobo_wbc/compat.py`.
   В одном модуле собраны все обращения к приватным/полуприватным местам mjlab/wbc-mjlab: менеджеры (`command_manager`, `reward_manager`, `action_manager`), мутируемые буферы `env.sim.*`, `MotionCommand.time_steps`/`tracked_joint_pos`/`trajectory_ids`/`motion.segment_*`, а также единственный хук `GrinderAlignedMotion._resample_command`.
   Класс создаётся лениво, чтобы импорт `compat` не запускал загрузку entry points mjlab и не создавал циклический импорт.
3. **Архитектурные стражи** — `wbc/tests/test_architecture.py`:
   - проверяет точные пины версий;
   - запрещает вендорить `mjlab`/`wbc_mjlab` внутрь `wbc/src`;
   - проверяет, что приватные обращения к runtime-интерфейсам встречаются только в `compat.py`.
4. **Публичные точки расширения** для нашей логики: `WbcRobotSpec`, `WbcTaskConfig`, `register_wbc_extension`, `make_base_wbc_env_cfg`, `MotionCommandCfg`, `apply_wbc`, свои reward/observation/termination-термы и `PolicyOnlyMotionTrackingRunner`.

## Точка пересмотра — этап 6 архитектуры

Вернуться к вопросу «оставаться ли на `wbc-mjlab`» на этапе 6 (`journal/2026-12-14-architecture-v2.md`), когда WBC подключается к балансу ног и потоку целей верхней политики. Триггеры:

- низкоуровневый WBC должен отслеживать поток чанков целей корпуса/рук от v3-политики, а не клипы `MotionCommand`, и клиповая модель начинает мешать;
- обновление `wbc-mjlab` ломает `compat.py` или требует всё больше обходных путей;
- policy-only ONNX/деплой-формат перестаёт покрывать наши цели.

Тогда правильный ход — **оставить `mjlab` как движок**, заменить только command/runner тонким собственным слоем и сохранить те же стражи (`compat.py` + тесты), а не уходить целиком в нативный MuJoCo и не форкать upstream.

## Проверка

- `make wbc-test` — 16 тестов, 1 skip;
- `uv lock --check`, `uv lock --project wbc --check`;
- `ruff check wbc h2/src h2/tests coforobo experiments` — чисто.
