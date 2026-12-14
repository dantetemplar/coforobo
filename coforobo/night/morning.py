"""Short, reproducible Russian handoff. All counts come from the offline report."""


from statistics import median


def num(x, decimals=2):
    return f'{x:.{decimals}f}'.replace('.', ',')


def wrist_findings(records):
    groups = {method: {(r['seed'], r['index'], r['pushed']): r['fork_N'] for r in records
                       if r['method'] == method and r['fork_N'] is not None}
              for method in ('stream_v1', 'observer')}
    base, observer = groups.values()
    common = sorted(base.keys() & observer.keys())
    if not common:
        return ''
    before, after = [median(group[key] for key in common) for group in (base, observer)]
    text = f'Медиана пиков на вилке по {len(common)} парам: {num(before)} → {num(after)} Н.'
    worst = max(common, key=lambda key: observer[key]-base[key])
    if observer[worst] > base[worst]:
        kind = 'с толчком' if worst[2] else 'без толчка'
        text += (f' В позе {worst[1]:02} {kind} пик вырос с {num(base[worst])}'
                 f' до {num(observer[worst])} Н.')
    return text


def handoff(data):
    demo = data['warp_demo']
    force = data['demo_forces']['demo_v1']['fork']
    push = data['mujoco']['push']
    low, high = push['shift_range_mm']
    static = data['mujoco']['stationary']
    unmatched = sum(r['baseline_only']+r['candidate_only'] for r in data['mujoco'].values())
    abl = data['ablation']
    early = data['early_demo']
    load = early['forces']['fork']
    main, observer = [], []
    for key, label in [('push', 'Толчок'), ('stationary', 'Покой')]:
        r = data['mujoco'][key]
        main.append(f"| MuJoCo | {label} | {r['baseline_pass']}/{r['pairs']} | {r['candidate_pass']}/{r['pairs']} |")
    for r in data['warp']['comparisons']:
        label = 'Толчок' if r['pushed'] else 'Покой'
        a, b, n = r['base_pass'], r['candidate_pass'], r['pairs']
        if r['candidate'] == 'observer':
            observer.append(f'| {label} | {a}/{n} | {b}/{n} |')
        else:
            main.append(f'| WBC-Mjlab | {label} | {a}/{n} | {b}/{n} |')
    observer_rows = [r for r in data['warp']['records'] if r['method'] == 'observer']
    missed = [f"{r['index']:02} ({num(r['fork_N'])} Н)" for r in observer_rows
              if r.get('fork_N') is not None and r['fork_N'] > 12]
    overloads = ', '.join(missed) if missed else 'нет зафиксированных'
    safety = []
    for r in data['early']['table']:
        label = 'Толчок' if r['suite'] == 'push' else 'Покой'
        wrist = '1 мм' if r['mode'] == 'observer' else '1,4 мм, раньше'
        safety.append(f"| {label} | {wrist} | {r['dual']}/{r['pairs']} | {r['instantaneous']}/{r['pairs']} |")
    gpu = data['acceleration'][1]
    return f"""# Coforobo · Результаты ночной смены

Срез: {data['updated']}. Расчёты выполнены локально. Расходы на облако: $0.

**Начните с [видео WBC-Mjlab](warp_stream_v1.mp4)** или [прогона MuJoCo с графиком нагрузки](early.mp4).
[Полный отчёт](index.html) · [методика](../../README.md) · [измерения](results.json).

В симуляции Unitree H2 начинает с пустыми руками. Левой рукой он берёт свободный
рожок, ставит на вилку кофемолки, правой нажимает кнопку. После условного помола
извлекает рожок и держит над ковриком. В демонстрации WBC-Mjlab рожок сдвинулся
на {num(demo['shift_mm'])} мм. Сигнал коррекции появился через {demo['delay_ms']} мс
симуляции. Подъём в конце — {num(demo['final_lift_mm'])} мм, пик на вилке —
{num(demo['limits']['fork_n']['peak'])} Н за 20 мс. Это отдельный пример, не среднее.

## Что дали свежие кадры

На вход политики поступают изображения двух камер на голове и углы суставов.
DINOv2 помогает выбрать блок движений, а GRU при подходе корректирует команды
левой руки каждые 100 мс. Нет отдельного детектора, координат предмета,
глубины симулятора или времени от начала эпизода. Это имитационное обучение плюс регулятор,
а не сквозное обучение с подкреплением.

| Среда | Условие | DINO | DINO + GRU |
|---|---|---:|---:|
{chr(10).join(main)}

Только полные пары с одинаковыми начальными условиями внутри серии. Серии разных
симуляторов нельзя складывать. В основной серии MuJoCo сдвиг составил
{num(low)}–{num(high)} мм, медиана реакции — {num(push['median_delay_ms'], 1)} мс.
Ложных коррекций в покое: {static['active']} из {static['pairs']}. Вне пар осталось попыток: {unmatched}.
В [контрольном эксперименте](ablation.png) с толчком живые кадры дали
{abl['success']['live']}/{abl['count']} успешных циклов. При подмене только входа GRU кадрами без
толчка результат упал до {abl['success']['sham']}/{abl['count']}.

## Главное ограничение — контакт с вилкой

Исходный критерий MuJoCo проверяет нормальную силу каждую миллисекунду.
В [исходной демонстрации](stream.mp4) её пик — {num(force['normal_peak_N'])} Н, но с учётом
трения норма среднего вектора за 20 мс составила **{num(force['vector_20ms_peak_N'])} Н**,
выше предела 12 Н. Высокую долю завершений в основной серии нельзя выдавать
за соблюдение обоих ограничений. В Warp проверяется именно полный вектор за 20 мс.

В WBC-Mjlab повторили те же задания с другой разгрузкой запястья. Вместо
отклонения большого пальца она использует оценку по четырём суставам пальцев.
Предел перемещения в обоих вариантах — 1 мм. Это не новые независимые сцены.

| WBC-Mjlab, DINO + GRU | Большой палец | Четыре сустава |
|---|---:|---:|
{chr(10).join(observer)}

Перегрузки у второго варианта, номера сцен: {overloads}.
{wrist_findings(data['warp']['records'])}
Полная доза при превышении нагрузки не засчитывается. В одном из отказов базовой DINO
[инструмент выпал](guard_card.jpg); проверка по энкодерам в отдельном повторе
прервала симуляцию до подъёма. Строгий допуск повторяемости команд 1 мрад
в парном прогоне с GRU не пройден. Это не аварийная остановка реального H2.

В другой серии MuJoCo (66742) раньше начинали разгрузку и увеличили её предел.
Проверяли и исходный критерий, и полный вектор за 20 мс на вилке и кнопке.
Последний столбец — дополнительная проверка вектора на каждом шаге 1 мс.

| Условие | Разгрузка | Оба критерия | Также за 1 мс |
|---|---|---:|---:|
{chr(10).join(safety)}

В [первом прогоне](early_audit.json) с ранней разгрузкой пик за 20 мс —
{num(load['vector_20ms_peak_N'])} Н, за 1 мс — {num(load['vector_1ms_peak_N'], 3)} Н. По {early['samples']} стереопарам
и энкодерам независимо восстановлены 28 200 команд приводов. Новый запуск даёт
близкое, но не побитово одинаковое движение. Эту настройку 1,4 мм не проверяли в Warp.

## Как повторить

Из корня проекта в сохранённых окружениях Linux:

```sh
make night-verify   # проверка архива и известных отказов, без переобучения
make stream-early   # два новых прогона MuJoCo, проверка и видео
make stream-warp    # новая симуляция Wbc-H2-Pickup на CPU
```

GTX 1650 ускоряет только зрительный энкодер. В замере с меньшей фоновой
нагрузкой медиана вызова с DINOv2 снизилась с {num(gpu['cpu']['median_ms'])} до
{num(gpu['measured']['dino']['median_ms'])} мс. Это не сквозная задержка системы.

До реального робота остаются проверка калибровки и кистей (в модели адаптированы
пальцы G1), расширение рабочей зоны и остановка до опасного контакта. Быстрая
коррекция прекращается перед закрытием кисти. Модель не перехватывает упавший
рожок и не симулирует частицы кофе. Приготовление эспрессо в задачу не входит.
"""
