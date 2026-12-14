"""Render the local Russian report. Plain offline HTML with no network dependencies."""
from html import escape
import json
from pathlib import Path

from coforobo.night.morning import handoff, wrist_findings
from coforobo.night.night_shift import NIGHT, atomic
from coforobo.night.night_summary import snapshot


STYLE = """
:root { color-scheme:dark; --paper:#0e161d; --section:#17252e; --ink:#f4f3e9; --dim:#afc2cc;
        --mint:#6be0b5; --gold:#ffbf74; --rule:#34434d; }
* { box-sizing:border-box }
body { margin:auto; padding:0 clamp(16px,5vw,84px) 72px; max-width:1420px; background:var(--paper);
       color:var(--ink); font:17px/1.55 system-ui,sans-serif; font-variant-numeric:tabular-nums }
header, nav, .links, .line { display:flex; align-items:center; gap:20px; flex-wrap:wrap }
header { justify-content:space-between; padding:26px 0; border-bottom:1px solid var(--rule) }
nav, small, figcaption, .muted, footer { font-size:14px; color:var(--dim) }
a { color:var(--mint); text-underline-offset:4px; text-decoration-thickness:1px }
nav a { color:var(--dim); text-decoration:none } a:hover, a:focus-visible { color:var(--ink); text-decoration:underline }
.brand, .tag { font:bold 14px/1.5 ui-monospace,monospace; text-transform:uppercase; letter-spacing:.11em; color:var(--mint) }
.brand { font-size:19px } .tag { margin:0 0 12px }
h1,h2,h3 { letter-spacing:-.03em; text-wrap:balance; margin:0 0 18px; line-height:1.13 }
h1 { font-size:clamp(33px,3.8vw,57px) } h2 { font-size:clamp(26px,3vw,42px) } h3 { font-size:22px }
section { border-bottom:1px solid var(--rule); padding:52px 0; scroll-margin-top:10px }
p { max-width:78ch; margin:0 0 20px } .lead { font-size:20px; color:var(--dim) }
figure { margin:0 } video, img { display:block; width:100%; height:auto; border-radius:13px; border:1px solid var(--rule); background:#060b0f }
figcaption { margin-top:12px } .grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:26px; align-items:start }
.hero { grid-template-columns:minmax(0,.84fr) minmax(0,1.16fr); align-items:center; gap:38px }
.stats { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(195px,100%),1fr)); gap:14px; margin:26px 0 10px }
.stats article,.card { border-radius:14px; padding:22px; background:var(--section); border:1px solid var(--rule) }
.stats strong { display:block; font-size:clamp(24px,2.4vw,36px); letter-spacing:-.025em; color:var(--mint) }
.links { font-size:15px; margin-top:14px } .wrap { overflow-x:auto; margin:18px 0 24px }
table { border-collapse:collapse; text-align:left; width:100%; font-size:15px; white-space:nowrap }
td, th { padding:12px 14px; border-bottom:1px solid var(--rule) } th { color:var(--dim); background:var(--section) }
td:first-child, th:first-child { padding-left:10px } summary { cursor:pointer; color:var(--mint); font-weight:600 }
.alert { color:var(--gold); border-left:3px solid; padding:4px 0 4px 18px; margin-top:18px }
pre { background:#091116; padding:20px; border-radius:12px; overflow:auto; font-size:14px; line-height:1.7 }
code { color:var(--mint); font-family:ui-monospace,monospace } li { margin-bottom:8px } footer { margin-top:30px }
@media (max-width:900px){.grid {grid-template-columns:1fr} section {padding:32px 0} header {gap:12px} nav {gap:12px}}
"""


def number(x, decimals=2):
    return f'{x:.{decimals}f}'.replace('.', ',')


def ratio(row, who):
    return f"{row[who+'_pass']} / {row['pairs']}"


def table(head, rows):
    if not rows:
        return '<p class="muted">Нет завершённых пар для сравнения.</p>'
    def cells(values, cell):
        return '<tr>'+''.join(f'<{cell}>{escape(str(v))}</{cell}>' for v in values)+'</tr>'
    return ('<div class="wrap"><table><thead>'+cells(head, 'th')+'</thead><tbody>'
            + ''.join(cells(row, 'td') for row in rows) + '</tbody></table></div>')


def stats(items):
    return '<div class="stats">'+''.join(
        f'<article><small>{escape(k)}</small><strong>{escape(v)}</strong></article>' for k, v in items)+'</div>'


def figure(path, caption):
    title = escape(caption, quote=True)
    if path.endswith('.mp4'):
        media = (f'<video controls playsinline preload="none" poster="{Path(path).with_suffix(".jpg")}" '
                 f'aria-label="{title}" src="{path}"><a href="{path}">Видео MP4</a></video>')
    else:
        media = f'<a href="{path}"><img loading="lazy" src="{path}" alt="{title}"></a>'
    return f'<figure>{media}<figcaption>{title}</figcaption></figure>'


def condition(disturbed):
    return 'Толчок' if disturbed else 'Без толчка'


def reason(text):
    messages = {'Failed seat': 'Недостаточно устойчивой опоры',
                'Failed grasp': 'Недостаточно устойчивого захвата',
                'Failed push': 'Недостаточная длительность нажатия',
                'Excess contact force': 'Перегрузка контакта',
                'Unexpected contact in insert': 'Столкновение при переносе',
                'Online referee did not confirm return': 'Возврат с полной дозой не подтверждён',
                'Force or travel exceeded': 'Превышение силы или хода',
                'ValueError: Stereo scene inconsistent with joint history': 'Кадры не согласуются с суставами'}
    return messages.get(text, text)


def force_section(data):
    table_rows = []
    for key, label in [('demo_v1', 'CPU'), ('demo_cuda', 'GPU')]:
        trial = data['demo_forces'][key]
        for contact, title in [('fork','Вилка'), ('button','Кнопка')]:
            r = trial[contact]
            table_rows.append((label, title, number(r['normal_peak_N']), number(r['vector_1ms_peak_N']),
                               number(r['vector_20ms_peak_N']), number(r['limit_N'], 0), r['over_limit_ms']))
    return f"""<details><summary>Нагрузка с учётом трения: проверка двух демонстраций</summary>
    <p>Повторили записанные команды приводов в MuJoCo с дополнительными датчиками полной силы.
    Оба раза получили исходные положения без расхождений. Нормальная сила не включает трение.
    В последних столбцах порог применяется к норме среднего вектора за 20 мс.</p>
    {table(['Зрение','Контакт','Нормаль, Н','Вектор 1 мс, Н','Вектор 20 мс, Н','Порог, Н','Выше, мс'], table_rows)}
    <p>Полный вектор, независимо вычисленный по контактам в мировой системе координат, совпал с показаниями
    датчиков. Эти два повтора одной сцены не позволяют пересчитать всю серию по дополнительному критерию.
    <a href="force_audit.json">Числа и ошибки измерения</a>.</p></details>"""


def dual_table(rows):
    names = {'stock': 'Без разгрузки', 'observer': 'До 1,0 мм', 'early': 'До 1,4 мм, раньше'}
    rendered = [(condition(r['suite']=='push'), names[r['mode']], f"{r['native']} / {r['pairs']}",
                 f"{r['dual']} / {r['pairs']}", f"{r['instantaneous']} / {r['pairs']}",
                 number(r['median_N']) if r['median_N'] is not None else '—', r['both_native']) for r in rows]
    return table(['Сцена','Кисть','Исходный критерий','Оба критерия','Также за 1 мс','Медиана пика, Н',
                  'Пар для медианы'], rendered)


def dual_section(data):
    info = data.get('dual')
    if not info or not info['observed']:
        return ''
    return f"""<h3 style="margin-top:32px">Сколько циклов проходят обе проверки нагрузки?</h3>
    <p>Отдельно проверили stream_v1 в MuJoCo на новых позициях, seed 55882. Сравниваем исходное
    управление и регулятор, который приподнимает запястье не более чем на 1 мм по отклонениям суставов пальцев.
    Дополнительные датчики нужны только для оценки.</p>
    {dual_table(info['table'])}
    <small>Записано {info['observed']} из {info['planned']} попыток. Только полные пары.
    «Оба» — полный цикл с исходной проверкой нормальных сил на каждом шаге 1 мс и с проверкой
    среднего вектора за 20 мс на вилке (≤12 Н) и кнопке (≤6 Н). «Также за 1 мс» — более строгая
    дополнительная проверка полного вектора на каждом шаге, рассчитана после серии.
    Медиана пиков вектора на вилке за 20 мс рассчитана
    по парам, где оба варианта прошли исходный критерий. <a href="dual_55882/">Исходные измерения</a>.</small>"""


def early_section(data):
    info = data.get('early')
    if not info or not info['observed']:
        return ''
    repeat = data['repeat_demo']
    demo = data['early_demo']
    fork = demo['forces']['fork']
    return f"""<h3 style="margin-top:32px" id="early">Более ранняя разгрузка кисти</h3>
    <p>Ещё одна парная серия MuJoCo, seed 66742. Вместо исходного контроллера без разгрузки
    здесь база — тот же регулятор по четырём суставам с пределом 1 мм. Во втором варианте
    он начинает поднимать запястье при оценке нагрузки 5,5 Н вместо 7 Н, предел — 1,4 мм.
    Оба варианта используют одни и те же веса и одинаковые критерии успеха.</p>
    {dual_table(info['table'])}
    <small>Записано {info['observed']} из {info['planned']} попыток. Медианы пиков за 20 мс на вилке —
    только по парам, в которых обе попытки прошли исходный критерий. Изменены сразу два параметра,
    их влияние по отдельности не измеряли. Это не серия WBC-Mjlab. <a href="dual_66742/">Телеметрия</a>.</small>
    <div class="grid" style="margin-top:26px">{figure('early.mp4','Первая попытка с толчком, 66742/00. График сравнивает нагрузки в двух физических прогонах. Толчок показан с замедлением ×0,25.')}
    <div><h3>Первый прогон с новым регулятором</h3>
    <p>Рожок сдвинулся на {number(demo['shift_mm'])} мм. Поправка включилась через {demo['delay_ms']} мс.
    Конечный подъём — {number(demo['final_lift_mm'])} мм. По {demo['samples']} стереопарам и показаниям суставов
    независимо восстановлены все 28 200 команд приводов.</p>
    <p>На вилке получено {number(fork['normal_peak_N'])} Н по нормали и {number(fork['vector_20ms_peak_N'])} Н за 20 мс.
    Оба критерия выполнены. Но пик полного вектора за 1 мс — {number(fork['vector_1ms_peak_N'], 3)} Н:
    это не гарантия мгновенной нагрузки ниже 12 Н.</p>
    <div class="links"><a href="early_sequence.jpg">Шесть кадров</a><a href="early_audit.json">Аудит</a>
    <a href="dual_66742/first_push_episode.npz">Состояния и стереопары</a></div></div></div>
    <details><summary>Новая симуляция и повтор записи — не одно и то же</summary>
    <p>При повторном запуске пары через <code>make stream-early</code> сохранился исход: контроль не прошёл
    обе проверки, а вариант с более ранней разгрузкой прошёл. Вектор за 20 мс достиг
    {number(repeat['forces']['fork']['vector_20ms_peak_N'], 4)} вместо {number(fork['vector_20ms_peak_N'], 4)} Н.
    Физические прогоны немного различаются. При воспроизведении каждого по собственным кадрам и энкодерам
    команды и положения восстановлены точно. Повтор не входит в счётчик испытаний.</p>
    <a href="repeat_66742/audit.json">Проверка повтора</a></details>"""


def load_table(main):
    rows = []
    for key, metrics in main.items():
        item = metrics.get('load_margin')
        if not item:
            continue
        seed, index = item['closest_case']
        rows.append((condition(key == 'push'), item['observed'], number(item['median_N'], 3),
                     number(item['maximum_N'], 6), number(item['margin_N'], 6),
                     item['within_half_N'], f'{seed} / {index:02}'))
    if not rows:
        return ''
    return f"""<details><summary>Как близко к пределу 12 Н работала кисть?</summary>
    {table(['Сцена','Успешных','Медиана пика, Н','Максимум, Н','Мин. запас, Н','Пик ≥ 11,5 Н','Ближе всего: seed / №'], rows)}
    <small>Только успешные прогоны stream_v1 из полных пар. Здесь нагрузка — сумма нормальных сил
    контактов корзины и вилки на каждом шаге 1 мс. Это другая метрика, чем в Warp.
    Дополнительные знаки показывают близость к порогу в симуляции, а не физическую точность.
    Успешный прогон с почти нулевым запасом не гарантирует устойчивости к малым изменениям.</small></details>"""


def overview(data):
    pushed = data['mujoco']['push']
    comparison = next((r for r in data['warp']['comparisons'] if r['pushed'] and
                       r['baseline'] == 'dino' and r['candidate'] == 'stream_v1'), None)
    if not comparison:
        return ''
    return f"""<p class="alert"><strong>Независимые испытания с толчком:</strong>
    DINO + GRU завершила {pushed['candidate_pass']} из {pushed['pairs']} циклов в <a href="#pairs">MuJoCo</a>
    и {comparison['candidate_pass']} из {comparison['pairs']} в <a href="#warp">WBC-Mjlab</a>.
    Это разные серии. Показанный в видео прогон в эти числа не входит.<br>
    Исходный критерий MuJoCo учитывает нормальную силу. С учётом трения пик в исходной демонстрации MuJoCo
    <a href="#loads">превысил 12 Н</a>. В Warp учитывается полный вектор за 20 мс.</p>"""


def breakdown(main):
    rows = []
    causes = []
    for key, metrics in main.items():
        label = condition(key == 'push')
        for item in metrics['by_seed']:
            shift = item['shift_range_mm']
            delay = item['delay_ms']
            n = item['total']
            rows.append((item['seed'], label, f"{item['baseline']} / {n}", f"{item['candidate']} / {n}",
                         f'{number(shift[0])}–{number(shift[1])}' if shift else '—',
                         number(delay, 1) if delay is not None else '—'))
        for method, reasons in metrics['reasons'].items():
            for cause, count in reasons.items():
                causes.append((method, label, reason(cause), count))
    return f"""<details><summary>По сериям и причинам отказов</summary>
    {table(['Seed','Сцена','База','Вариант','Сдвиг, мм','Медиана, мс'], rows)}
    <p class="muted">До 12 сцен на seed. Сдвиг замерен через 3,7 с от начала эпизода относительно стартовой позы,
    если попытка не прервалась раньше. Задержка считается по фактическим срабатываниям после толчка.</p>
    {table(['Метод','Сцена','Причина','Отказов'], causes) if causes else 'Нет зарегистрированных отказов.'}
    </details>"""


def grip_section(records):
    groups = {'Диагностика 00–03': [], 'Проверка 04–05': [], 'Повтор с observer': []}
    for r in records:
        group = ('Повтор с observer' if r['method'] == 'observer' else
                 'Диагностика 00–03' if r['index'] <= 3 else 'Проверка 04–05')
        groups[group].append(r)
    results = []
    for label, rows in groups.items():
        if not rows:
            continue
        logged = [r for r in rows if 'grip_warning_ms' in r]
        counts = []
        for passed in (True, False):
            selected = [r for r in logged if r['success'] == passed]
            alerts = sum(r['grip_warning_ms'] is not None for r in selected)
            counts.append(f'{alerts} / {len(selected)}' if selected else '—')
        results.append((label, len(logged), len(rows)-len(logged), *counts))
    return f"""<details><summary>Можно ли заметить перекос захвата до подъёма?</summary>
    <p>Дополнительная проверка в записи: после команды на закрытие сравниваем отклонения двух суставов
    от целевых углов. Три подряд аномальных измерения вызывают предупреждение. Вход — только команды и энкодеры кисти.</p>
    {table(['Сцены', 'Записей', 'Нет записи', 'Сигналы на успешных', 'Сигналы на отказах'], results)}
    <small>Правило подобрано после просмотра сцен 00–03. Это не новый прогон: предупреждения восстановлены
    на имеющихся фрагментах. Отказ может быть связан с вилкой, а не с захватом, поэтому последний столбец
    не измеряет точность обнаружения перекоса. В основных испытаниях этот фильтр не останавливал симуляцию.</small></details>"""


def guard_outcomes(data):
    stopped, lift = data['guard']
    info = data['drift']
    names = {'joints': 'История суставов', 'dino': 'Стереопары DINOv2', 'gru': 'Фрагменты кадров GRU'}
    contrasts = [(names[r['channel']], number(r['min_peak_mrad'], 3), number(r['max_peak_mrad'], 3))
                 for r in info['contrasts']]
    rows = [(r['method'], number(r['end_ms']/1000), 'Остановка' if r['refused'] else 'Подъём',
             number(r['max_action_difference_rad']*1000, 3), 'Да' if r['command_match'] else 'Нет')
            for r in data['guard']]
    return f"""<h3 style="margin-top:32px">Отдельный повтор с остановкой симуляции</h3>
    <div class="grid"><div><p>На известной проблемной позе 9741/03 включили проверку кисти в самом симуляторе.
    DINO остановился в {number(stopped['end_ms']/1000)} с, когда рожок ещё лежал на коврике.
    В другой попытке с тем же толчком DINO + GRU поднял его на {number(lift['lift_mm'], 1)} мм.</p>
    <p>Проверяли только захват и подъём, а не установку на вилку. Ни один повтор не добавлен к успешным циклам.</p>
    <p class="alert">Строгая сверка команд с исходными попытками не пройдена: в прогоне с GRU расхождение
    выше допуска 1 мрад. Это не доказательство идентичности движений до остановки.</p></div>
    {figure('guard_card.jpg','Слева — исходный отказ. В центре и справа — последние сохранённые позы двух повторов, за 20 мс до окончания каждого.')}</div>
    <details><summary>Сверка с исходными попытками</summary>
    {table(['Метод','Окончание, с','Итог повтора','Макс. разница команд, мрад','В допуске'], rows)}
    <a href="guard_9741/">Телеметрия и команды</a> · <a href="guard.log">Журнал проверки</a></details>
    <details><summary>Какой вход сильнее всего изменил команды в этой паре?</summary>
    <p>Проверили первые 6,7 с двух прогонов с GRU. Для каждого восстановили по {info['images']} стереопар
    из записанных состояний Warp. Затем воспроизвели восемь комбинаций трёх входов из двух записей.
    Для каждого входа есть четыре сравнения: два других входа в паре одинаковы.</p>
    {table(['Меняли только','Мин. пик разницы, мрад','Макс. пик разницы, мрад'], contrasts)}
    <p>Наибольшее изменение дали кадры GRU. Максимальное расхождение положения рожка в физических прогонах
    до толчка — {number(info['before_push_delta_mm'], 5)} мм, за весь отрезок — {number(info['max_position_delta_mm'], 3)} мм.
    Это не повтор одного и того же наблюдения. При воспроизведении каждого прогона по собственным данным
    ошибка восстановления его команд не превысила {number(max(r['peak_mrad'] for r in info['same_inputs']), 4)} мрад.</p>
    <small>Это проверка чувствительности по записям одной сцены. Для смешанных входов физику не запускали.
    Пики нельзя складывать. <a href="guard_probe.npz">Команды</a> · <a href="guard_views.npz">Стереопары</a></small></details>"""


def wrist_section(records):
    readings, comparisons = [], []
    alternatives = {(r['seed'], r['index'], r['pushed']): r for r in records if r['method'] == 'observer'}
    for r in records:
        if r['method'] != 'stream_v1':
            continue
        label = f"{r['index']:02} · {condition(r['pushed'])}"
        p = r.get('probe')
        if p:
            readings.append((label, number(r['fork_N']), p['peak_window_start_ms'], number(p['before_N']),
                             number(p['thumb_demand_mm']), number(p['observer_demand_mm']), number(p['logged_relief_mm'])))
        other = alternatives.get((r['seed'], r['index'], r['pushed']))
        if not other:
            continue
        def pair(field, fmt):
            return ' → '.join(fmt(x[field]) if x.get(field) is not None else '—' for x in (r, other))
        comparisons.append((label, pair('fork_N', number), pair('fork_over_ms', str),
                            pair('final_dose', lambda x: f'{x:.0%}'),
                            pair('success', lambda x: 'да' if x else 'нет')))
    section = ''
    if comparisons:
        section = f"""<h3>Как изменилась нагрузка в отдельных сценах?</h3>
        <p>Одна и та же зрительная политика, большой палец → четыре сустава. Показаны пары, в которых
        оба прогона зарегистрированы. Меньший пик сам по себе не означает успех: важны нажатие, доза и возврат.</p>
        {table(['Сцена 9741', 'Пик на вилке, Н', 'Выше 12 Н, мс','Доза','Успех'], comparisons)}"""
    if readings:
        section += f"""<details><summary>Когда контроллер мог разгрузить вилку сильнее?</summary>
        <p>Диагностика по записям stream_v1 без observer. За 100 мс до максимума нагрузки сравнили два
        запроса на подъём запястья по одним и тем же показаниям суставов. Предел обоих — 1 мм.
        Последний столбец — фактическая команда после сглаживания для большого пальца.</p>
        {table(['Сцена 9741', 'Пик, Н', 'Начало окна пика, мс', 'За 100 мс, Н', 'Палец, мм', 'Observer, мм', 'Команда, мм'], readings)}
        <small>Это расчёт по полным записям с контактом, а не физический прогон с новой командой.
        Пик выбран задним числом. В управлении нет информации о времени или нагрузке на вилке.</small></details>"""
    return section


def transfer_section(records):
    if not records:
        return ''
    stats = []
    for method in ('dino', 'stream_v1'):
        for pushed in (True, False):
            group = [r for r in records if r['method'] == method and r['pushed'] == pushed]
            if group:
                stats.append((method, condition(pushed), len(group), sum(r['warp_ok'] for r in group),
                              sum(r['mujoco_ok'] for r in group), sum(r['warp_ok'] and r['mujoco_ok'] for r in group)))
    trials = []
    for r in records:
        end = r['failure'] or 'Цикл завершён'
        if 'latched_ms' in r and end.startswith('Failed push at'):
            end = f"Нажатие: {r['latched_ms']} из 120 мс после срабатывания"
        net = number(r['recorded_net_N']) + ('' if r['mujoco_ok'] else '*')
        trials.append((r['index'], condition(r['pushed']), r['method'],
                       number(r['warp_peak_N']) if 'warp_peak_N' in r else '—', net, end))
    completed = [r for r in records if r['mujoco_ok']]
    high = sum(r['recorded_net_N'] > 12 for r in completed)
    return f"""<details><summary>Повтор тех же условий в MuJoCo · {len(records)} из 18 попыток</summary>
    <p>Повторили исходные позы и воздействие из Warp в MuJoCo: сила действует 20 мс,
    команды подаются с частотой 50 Гц и интерполируются до 1 кГц, разгрузка кисти до 1 мм.
    Каждая политика заново получает кадры и углы суставов, а не воспроизводит записанные команды.</p>
    {table(['Метод','Сцена','Пар','Успех Warp','Успех MuJoCo','Оба'], stats)}
    <p>Это диагностика, не новые независимые позы. У симуляторов разные контакты и критерии оценки.
    В частности, в MuJoCo проверяется время удержания нажатия после срабатывания,
    в Warp — непрерывное нажатие в течение 80 мс перед началом дозирования.</p>
    <p>Проверка по двум способам подсчёта нагрузки на вилке: в {high} из {len(completed)} успешных по
    исходным критериям MuJoCo попыток норма среднего вектора с учётом трения превышает 12 Н.
    Это не те же силы, что сумма нормальных составляющих. Одновременное выполнение обоих ограничений
    нельзя считать подтверждённым для таких попыток.</p>
    {table(['№','Сцена','Метод','Warp, Н','MuJoCo, Н','Итог MuJoCo'], trials)}
    <small>Здесь обе нагрузки рассчитаны по векторам сил за 20 мс. Это дополнительное сравнение,
    оно не подменяет исходное ограничение на каждом шаге MuJoCo. * Пик только по сохранённой части до прерывания.
    «—» Нет полной записи Warp. <a href="transfer_9741/">Архивы</a>.</small></details>"""


def lead_section(transfer, lead):
    if not lead:
        return ''
    control = {r['trial']: r for r in transfer}
    pairs = [(control[r['trial']], r) for r in lead]
    def score(i):
        native = sum(pair[i]['mujoco_ok'] for pair in pairs)
        strict = sum(pair[i]['mujoco_ok'] and pair[i]['recorded_net_N'] <= 12 for pair in pairs)
        return f'{native} / {len(pairs)}', f'{strict} / {len(pairs)}'
    def describe(r):
        if r['mujoco_ok']:
            return 'Пройдено' if r['recorded_net_N'] <= 12 else 'Пройдено, но вектор >12 Н'
        return reason(r['failure'].split(' at ')[0])
    rows = [(a['index'], condition(a['pushed']), a.get('latched_ms','—'), b.get('latched_ms','—'),
             describe(a), describe(b)) for a,b in pairs]
    return f"""<details><summary>Дополнительная проверка: упреждение правой руки</summary>
    <p>В MuJoCo с командами 50 Гц некоторые попытки не выдержали 120 мс после срабатывания кнопки.
    На тех же позах stream_v1 повторили с упреждением суставных целей правой руки на 6 мс.
    Поправка пропорциональна изменению между двумя последними командами и ограничена 1 мрад на сустав.
    Судья, палец, левая рука и сеть не изменены.</p>
    {table(['Вариант','Успех MuJoCo','И вектор вилки ≤12 Н'], [('Исходный', *score(0)), ('С упреждением', *score(1))])}
    {table(['№','Сцена','Исх., мс','Вариант, мс','Исходный итог','Новый итог'], rows)}
    <small>Время — число миллисекунд после срабатывания до конца окна нажатия. «—» — более ранний отказ.
    Повтор на известных сценах, не новая независимая оценка и не изменение WBC-Mjlab.
    <a href="lead_9741/">Телеметрия</a>.</small></details>"""


def warp_section(data):
    demo = data['warp_demo']
    comp = data['compliance']
    live = data['warp']
    pairs = [(r['baseline'], r['candidate'], condition(r['pushed']), ratio(r, 'base'), ratio(r, 'candidate'))
             for r in live['comparisons']]
    trials, alerts = [], []
    for r in live['records']:
        peak = '—' if r['fork_N'] is None else number(r['fork_N'])
        if 'sampled_fork_lower_bound' in r:
            peak = '≥ '+number(r['sampled_fork_lower_bound'])+'*'
        if 'partial_peak_N' in r:
            peak = number(r['partial_peak_N'])+'†'
            if r.get('first_over_end_ms') is not None:
                alerts.append(f"<li>{r['seed']} / {r['index']} · {escape(r['method'])}, {condition(r['pushed'])}: "
                              f"превышение в {number(r['first_over_end_ms']/1000)} с, пик {peak} Н "
                              f"в {number(r['partial_peak_end_ms']/1000)} с, конец записи "
                              f"в {number(r['observed_steps']/50)} с.</li>")
        dose = f"{r['final_dose']:.0%}" if 'final_dose' in r else '—'
        trials.append((f"{r['seed']} / {r['index']}", condition(r['pushed']), r['method'],
                       peak, r.get('fork_over_ms', '—'), dose,
                       r.get('grip_warning_ms') or ('нет' if 'grip_warning_ms' in r else '—'),
                       'Пройдено' if r['success'] else reason(r['failure'])))
    warning = ('<p>В этих прерванных попытках вилка была перегружена ещё до остановки политики. '
               'Проверка пределов при оценке не заменяет аварийную остановку.</p><ul>' + ''.join(alerts) + '</ul>'
               if alerts else '')
    failed = sum(not r['success'] for r in live['records'])
    return f"""<section id="warp"><p class="tag">03 / WBC-Mjlab · Warp</p>
<h2>Контакт с вилкой</h2>
<div class="grid"><div><p>В отдельной паре прогонов без толчка изменили только податливость кисти.
При отклонении сустава большого пальца контроллер немного приподнимает запястье. Сила на вилке в контроллер не поступает.</p>
{stats([('Первый пик',number(comp['initial']['peak'])+' Н'),('С компенсацией',number(comp['compliant']['peak'])+' Н')])}
<p class="muted">Показана норма среднего вектора силы за 20 мс, не мгновенная нагрузка. Порог — 12 Н.</p>
<div class="links"><a href="warp_compliant_1.mp4">Видео без толчка</a><a href="warp_audit.json">Проверка</a></div></div>
{figure('fork_comparison.png','Одинаковая сцена. Пик снизился на '+number(comp['peak_reduction_pct'],1)+'%.')}</div>
<h3 style="margin-top:32px">Серия на других позах</h3>
<p>В обеих политиках действует одинаковая компенсация до 1 мм. В варианте observer вместо одного сустава
используется оценка нагрузки по четырём суставам пальцев. В таблице — только общие условия в каждой паре.</p>
{table(['База','Вариант','Сцена','База: успех','Вариант: успех'],pairs)}
<p class="alert">В серии зарегистрировано отказов: {failed} из {len(trials)} попыток всех вариантов.
{wrist_findings(live['records'])}
Если помол завершён, но превышен предел нагрузки, попытка не засчитывается.</p>
{warning}
<details><summary>Все прогоны Warp и причины отказов</summary>
{table(['Seed / №','Сцена','Вариант','Вилка, Н','Выше 12 Н, мс','Доза','Сигнал кисти¹, мс','Итог'],trials)}
<p class="muted">* При досрочном отказе без полного архива приведён максимум редких печатных отсчётов,
а не точный пик. † По частичной записи до остановки на частоте 50 Гц. «—» означает отсутствие данных,
не нулевую нагрузку. Для сохранённых записей длительность превышения
равна сумме 20-мс окон, не обязательно непрерывных. ¹ Первое предупреждение при повторе записи, см. ниже.</p></details>
{transfer_section(data.get('transfer', []))}
{lead_section(data.get('transfer', []), data.get('lead', []))}
{grip_section(live['records'])}
{wrist_section(live['records'])}
{guard_outcomes(data)}
<div class="links"><a href="warp_stream_audit.json">Аудит демонстрации: {demo['steps']} шагов</a>
<a href="warp_stream_v1.npz">Телеметрия NPZ</a><a href="warp_reconstruction.json">Повтор команд по реконструированным кадрам</a>
<a href="warp_9741/">Серия 9741</a><a href="observer_9741/">Повторы с регулятором</a></div></section>"""


def sensor_section(data):
    rows = []
    notes = []
    for exp in data['sensors']:
        notes.append(f"{exp['candidate']} / {exp['seed']}: {exp['completed']} из {exp['planned']} записей")
        for profile, suites in exp['results'].items():
            for suite, row in suites.items():
                if row['pairs']:
                    rows.append((exp['seed'], exp['reference'], exp['candidate'],
                                 'Чистые' if profile == 'clean' else 'Искажённые',
                                 condition(suite=='push'), ratio(row,'baseline'), ratio(row,'candidate'),
                                 f"{row['base_active']} / {row['active']}", row['early'] if suite == 'push' else '—'))
    return f"""<section id="stress"><p class="tag">04 / Камеры</p><h2>Что будет при ухудшении изображения?</h2>
<p>Проверяем все кадры, включая первый: яркость ×0,9, шум RGB σ=2/255 и JPEG с качеством 95.
Вариант stream_aug1 обучался на дополнительных изображениях, stream_aug2 добавляет словари визуальных признаков
для разных условий съёмки, stream_aug3 дополнительно обучает GRU при изменениях яркости и погрешностях первого обзора.
Пороги отказа и критерии успеха не меняются.</p>
{table(['Seed','База','Вариант','Кадры','Сцена','Успех базы','Успех варианта','Коррекции¹','До толчка²'],rows)}
<p>¹ Число попыток, когда сработала коррекция: база / вариант. ² Сколько раз вариант сработал ещё до толчка.
Срабатывание в неподвижной сцене — ложная тревога даже при успешном цикле.</p>
<p class="muted">{escape(' · '.join(notes))}. Для одной сцены с одним seed контрольные прогоны переиспользуются,
а не считаются дополнительными опытами. Неполные пары в доли успеха не входят.</p></section>"""


def servo_section(data):
    pairs = data.get('servo', {})
    results = []
    for key, metrics in pairs.items():
        if not metrics['pairs']:
            continue
        peaks = [metrics[name+'_fork_median_N'] for name in ('stock', 'adaptive')]
        results.append((condition(key == 'push'), ratio(metrics, 'baseline'), ratio(metrics, 'candidate'),
                        metrics['both_pass'], *(number(x) if x is not None else '—' for x in peaks)))
    if not results:
        return ''
    return f"""<section id="servo"><p class="tag">05 / Регулятор · MuJoCo</p>
<h2>Та же политика, другой регулятор</h2>
<p>В двух проблемных сценах основной вариант слишком поздно установил рожок или перегрузил вилку.
Проверяем доработку на других сценах, seed 8893. В обоих случаях сеть stream_v1 одна и та же.
Кандидат добавляет демпфирование поворота корпуса, небольшое упреждение движения кисти вниз и разгрузку по показаниям суставов пальцев.</p>
{table(['Сцена','База','Вариант','Оба успешны','Пик базы, Н','Пик варианта, Н'],results)}
<p class="muted">Последние два столбца — медианы пиков на вилке только в тех парах, где успешно завершились оба цикла.
Пропущенный контакт не считается уменьшением нагрузки. Проверяется весь набор изменений, не вклад каждого по отдельности.</p>
<a href="servo_8893/">Исходные прогоны</a></section>"""


def lag_section(data):
    info = data.get('lag')
    if not info or not info['observed']:
        return ''
    rows = [('Обычный' if r['suite'] == 'ordinary' else 'Поздний', r['delay'],
             f"{r['success']} / {r['total']}", r['no_detection'], r['premature'],
             number(r['response_ms'], 1) if r['response_ms'] is not None else '—')
            for r in info['table'] if r['total']]
    return f"""<h3 style="margin-top:32px">Что если кадры приходят с задержкой?</h3>
    <p>В дополнительной серии задерживаются только кадры быстрой коррекции. DINOv2 и датчики суставов
    остаются актуальными. Для каждого положения и толчка сравниваются три задержки: 0, 100 и 300 мс.
    Позднее воздействие в 2,85–3,10 с выходит за диапазон времени толчков при обучении.</p>
    {table(['Толчок', 'Задержка, мс','Завершено','Нет сигнала','Ранний сигнал','Медиана реакции, мс'],rows)}
    <small>Завершено {info['observed']} из {info['planned']} попыток. Учитываются полные тройки.
    Медиана — только по сигналам после толчка. Это проверка задержки данных, не измерение скорости оборудования.
    <a href="delay_79533/">Прогоны</a>.</small>"""


def edge_section(data):
    info = data.get('edge')
    if not info or not info['observed']:
        return ''
    labels = {'fresh': 'Толчок', 'stale': 'Толчок', 'stationary': 'Покой'}
    rows = [(labels[r['suite']], r['delay'], 'Обычное' if r['choice']=='base' else 'Дольше',
             f"{r['success']} / {r['n']}", r['signals'], r['premature'] if r['suite']!='stationary' else '—',
             number(r['lock_ms'], 0) if r['lock_ms'] is not None else '—') for r in info['table'] if r['n']]
    return f"""<h3 style="margin-top:32px">Успевает ли робот исправить захват при задержке 600 мс?</h3>
    <p>Второй эксперимент на шести других позах. Сравниваем два окна зрительной коррекции при одних и тех же весах.
    Во втором варианте локоть может сильнее согнуться до отключения обновлений. Ограничение по большому пальцу
    не менялось. Толчок происходит через 3–3,1 с. Задержка затрагивает только изображения GRU.</p>
    {table(['Сцена','Задержка, мс','Окно','Успех','Сигналы','До толчка','Блокировка, мс'],rows)}
    <small>Записано {info['observed']} из {info['planned']} попыток, в таблице только полные пары.
    Блокировка — медиана времени отключения коррекции от начала эпизода по зарегистрированным срабатываниям.
    В покое любой сигнал коррекции ложный. Это не основной режим. <a href="edge_68432/">Прогоны</a>.</small>"""


def sync_section(data):
    info = data.get('sync')
    if not info or not info['observed']:
        return ''
    rows = [('Толчок' if r['suite'] == 'stale' else 'Покой',
             'Текущие' if r['choice'] == 'live' else 'На момент кадра',
             f"{r['success']} / {r['n']}", r['signals'], r['premature'] if r['suite'] == 'stale' else '—')
            for r in info['table'] if r['n']]
    return f"""<details><summary>Что если совместить кадры с показаниями суставов?</summary>
    <p>Ещё шесть поз, задержка кадров GRU 600 мс и удлинённое окно в обоих вариантах. Для GRU берём
    либо текущие углы суставов, либо углы на момент съёмки. Данные для DINOv2, приводов и блокировки
    коррекции остаются актуальными. Время в нейросеть не передаётся.</p>
    {table(['Сцена','Энкодеры для GRU','Успех','Сигналы','До толчка'], rows)}
    <small>Записано {info['observed']} из {info['planned']} попыток. Сравнение по полным парам.
    <a href="edge_48100/">Прогоны</a>.</small></details>"""


def timings(data):
    report = data.get('latency', {})
    if not report:
        return ''
    categories = {'dino': 'DINOv2 + выбор блока', 'residual': 'Обновление GRU', 'decode': 'Без нового кадра'}
    rows = [(categories[key], r['n'], number(r['median_ms']), number(r['p95_ms']), r['over_period'])
            for key, r in report.items()]
    heavy, light = data['acceleration']
    demo = data['cuda_demo']
    speed = []
    for load, run in (('Высокая', heavy), ('Ниже', light)):
        for device, r in [('CPU', run['cpu']), ('CPU + GPU', run['measured']['dino'])]:
            speed.append((load, device, r['n'], number(r['median_ms']), number(r['p95_ms']),
                          number(r['worst_ms']), r['over_period']))
    return f"""<h3>Скорость расчёта команд</h3>
    <p>С более свободным процессором и {escape(light['device'])} медиана вызова DINOv2 с выбором блока снизилась
    с {number(light['cpu']['median_ms'])} до {number(light['measured']['dino']['median_ms'])} мс.
    При высокой нагрузке на компьютер даже ускоренный вариант часто не укладывался в 100 мс.</p>
    {table(['Нагрузка', 'Расчёт', 'Вызовов', 'Медиана, мс', 'P95, мс', 'Макс., мс', 'Дольше 100 мс'], speed)}
    <small>В каждой серии один проход на CPU и пять с ускорением на тех же кадрах. На GPU перенесли только зрительный энкодер.
    Между сериями изменились нагрузка и способ смешивания команд. Измеряется вызов сети после прогрева, без камеры, симуляции и приводов.</small>
    <p>При повторе демонстрации MuJoCo с GPU и живыми кадрами робот поднял рожок на {number(demo['final_lift_mm'])} мм,
    пик нормальной силы — {number(demo['fork_N'])} Н. Полный вектор за 20 мс достиг
    {number(data['demo_forces']['demo_cuda']['fork']['vector_20ms_peak_N'])} Н, выше 12 Н.
    Повтор той же сцены не входит в счётчик дополнительных успехов.</p>
    <div class="links"><a href="cuda_latency.json">Первая серия</a><a href="cuda_latency_light.json">Вторая серия</a>
    <a href="audit_cuda.json">Проверка прогона с GPU</a></div>
    <details><summary>Разбивка на CPU в отдельном окружении</summary>
    {table(['Вызов', 'Измерений', 'Медиана, мс', 'P95, мс', 'Дольше 100 мс'], rows)}
    <p>Повтор вычислений в одном потоке под нагрузкой, без загрузки модели, камеры, физики и сервоприводов.
    Каждые 1,2 с нужен новый блок DINOv2, между ними на подходе работает GRU. Чтобы выдавать
    все команды в реальном времени, каждый вызов должен уложиться в 100 мс, включая обработку данных.
    Гарантий работы в реальном времени нет. <a href="cpu_latency.json">Все измерения</a>.</p></details>"""


def html(data):
    main = data['mujoco']
    push = main['push']
    demo = data['demo']
    warp = data['warp_demo']
    abl = data['ablation']
    delay = push['median_delay_ms']
    outcomes = [(condition(k=='push'), ratio(r,'baseline'), ratio(r,'candidate'), r['improved'],r['regressed'],
                 f"{r['active']} / {r['pairs']}") for k,r in main.items()]
    failures = [(condition(k=='push'), f"{f['seed']} / {f['index']}", f['reason'])
                for k,r in main.items() for f in r['failures']]
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Coforobo · H2 — результаты испытаний</title>
<style>{STYLE}</style></head><body><header><span class="brand">COFOROBO / H2</span>
<nav><a href="MORNING.md">Краткий отчёт</a><a href="#pairs">Испытания</a><a href="#eyes">Зрение</a><a href="#warp">Нагрузка</a><a href="#stress">Шум</a><a href="#run">Запуск</a></nav></header>
<main><section><div class="grid hero"><div><p class="tag">Unitree H2 · Симуляция</p>
<h1>Рожок сдвинулся.<br>H2 изменил движение руки.</h1>
<p class="lead">H2 работает по двум камерам на голове и показаниям суставов. Без отдельного детектора, карты глубины и координат предмета.</p>
<div class="links"><a href="warp_stream_v1.mp4" download>Скачать видео Warp</a><a href="#early">MuJoCo с разгрузкой кисти</a></div></div>
{figure('warp_stream_v1.mp4','Демонстрация в WBC-Mjlab. Внешние ракурсы воспроизводят записанные состояния, политика их не видит.')}</div>
{stats([('Сдвиг в этом прогоне',number(warp['shift_mm'])+' мм'),('Сигнал коррекции',str(warp['delay_ms'])+' мс'),('Подъём в конце',number(warp['final_lift_mm'])+' мм'),('Пик на вилке',number(warp['limits']['fork_n']['peak'])+' Н')])}
<small>Один успешный пример, не средний результат. Время симуляции не учитывает задержку вычислений.</small>
{overview(data)}</section>
<section id="pairs"><p class="tag">01 / Парные испытания · MuJoCo</p><h2>Нужны ли свежие кадры?</h2>
<p>База — DINOv2 с длинными блоками команд. Вариант stream_v1 пересматривает движение каждые 100 мс во время подхода.
В каждой паре совпадают поза, положение кофемолки и внешнее воздействие. Сравниваются только полные пары.</p>
{table(['Условие','База DINO','DINO + GRU','Исправлено','Ухудшено','Коррекция'],outcomes)}
<p>Успех — захват свободного рожка, перенос, установка на вилку, нажатие, условный помол и устойчивый возврат без повторной попытки.
Исправлено — новая политика справилась там, где база отказала. Ухудшено — наоборот.</p>
<p class="muted">Медиана задержки включения коррекции после толчка: {number(delay,0) if delay is not None else '—'} мс.
Активаций до толчка: {push['early']}. Непарных попыток: {sum(r['candidate_only']+r['baseline_only'] for r in main.values())}.</p>
<p class="alert" id="loads">В демонстрации MuJoCo пик нормальной силы на вилке —
{number(data['demo_forces']['demo_v1']['fork']['normal_peak_N'])} Н. С учётом трения пик за 20 мс —
{number(data['demo_forces']['demo_v1']['fork']['vector_20ms_peak_N'])} Н, выше ограничения 12 Н.
Результаты выше получены по исходным критериям и не гарантируют соблюдения второго ограничения.</p>
{force_section(data)}
{dual_section(data)}
{early_section(data)}
{load_table(main)}
{breakdown(main)}
<details><summary>Отказы stream_v1 в парных сценах ({len(failures)})</summary>
{table(['Условие','Seed / №','Причина'],failures) if failures else 'Нет зарегистрированных отказов.'}</details>
<div class="links"><a href="PAIRED.md">Протокол</a><a href="paired.json">Пары JSON</a><a href="trials/">Отдельные испытания</a></div></section>
<section id="eyes"><p class="tag">02 / Зрительная обратная связь</p><h2>Одна и та же сцена, разные наблюдения</h2>
<div class="grid">{figure('stream.mp4','MuJoCo. Сдвиг '+number(demo['shift_mm'])+' мм. Вокруг толчка показан замедленный фрагмент ×0,25.')}
{figure('ablation.png','Подмена касается только входа GRU. Нажмите на изображение, чтобы увеличить.')}</div>
{stats([(label, f"{abl['success'][k]} / {abl['count']}") for k,label in [('control','Без толчка'),('live','Толчок · актуальные кадры'),('sham','Толчок · подмена кадров')]])}
<p>В третьем варианте GRU видит запись из первого, без толчка. После общего начального обзора DINOv2 продолжает получать живые кадры.
Физическое воздействие и начальные позы во втором и третьем вариантах одинаковые. Это отдельная серия, её не прибавляем к таблице выше.</p>
{timings(data)}
{lag_section(data)}
{edge_section(data)}
{sync_section(data)}
<div class="links"><a href="stream_sequence.jpg">Серия кадров</a><a href="audit_v1.json">Воспроизведение приводов</a><a href="ablation_stream_v1_4287/">Наблюдения GRU</a></div></section>
{warp_section(data)}{sensor_section(data)}{servo_section(data)}
<section id="run"><p class="tag">06 / Воспроизведение</p><h2>Как повторить</h2>
<pre><code>make stream          # запуск симуляции с толчком
make stream-check    # независимый повтор приводов и решений
make stream-early    # два новых запуска 66742/00, проверка и видео
make stream-warp     # полный цикл WBC-Mjlab на CPU
make stream-video    # отрисовка записи MuJoCo
make night-verify    # сверка архива после фиксации контрольных сумм</code></pre>
<p>Проверено в симуляции, не на физическом H2. Пальцы адаптированы из модели G1. Геометрия станции известна при обучении.
Перед смыканием пальцев основная политика блокирует быструю зрительную коррекцию. Удержание равновесия и компенсация нагрузки — отдельные регуляторы.
Условный помол не моделирует частицы кофе.</p>
<div class="links"><a href="../../README.md">Методика</a><a href="results.json">Сводка JSON</a><a href="stream_v1.pt">Веса GRU</a></div></section></main>
<footer>Срез результатов: {escape(data['updated'])}. Для просмотра без сети сохраните структуру каталогов проекта.</footer></body></html>"""


if __name__ == '__main__':
    data = snapshot()
    atomic(NIGHT / 'results.json', json.dumps(data, indent=2, allow_nan=False))
    atomic(NIGHT / 'MORNING.md', handoff(data))
    atomic(NIGHT / 'index.html', html(data))
    print(NIGHT / 'index.html')
