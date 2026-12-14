"""Local viewer for the two fixed field4 development groups, including failures."""
import argparse
from html import escape
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED

import av
import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.bare.bare_report import review
from experiments.common.stable_review import load


def verify_movie(path,ms):
    info = load(path.with_suffix('.json'))
    if info['fps']!=25 or info['sha256']!=digest(path):
        raise ValueError('Different movie')
    with av.open(str(path)) as clip:
        stream = clip.streams.video[0]
        if stream.average_rate!=25:
            raise ValueError('Wrong playback speed')
        ts = [float(f.pts*f.time_base) for f in clip.decode(stream)]
    np.testing.assert_allclose(ts,np.arange(0,ms,40)*.001,rtol=0.,atol=1.e-8)
    if info['frames']!=len(ts):
        raise ValueError('Different frame count')
    return info


def gallery(root):
    seeds = set()
    hashes = None
    sections,files = [],[]
    for group in ('clear','replica'):
        cohort = review(root,group)
        if cohort!=load(root/f'{group}_review.json') or (hashes and cohort['weights']!=hashes):
            raise ValueError('Changed cohort or weights')
        hashes = cohort['weights']
        rows = cohort['records']
        movie = root/f'{group}_grid.mp4'
        info = verify_movie(movie,max(r['steps'] for r in rows))
        files += [movie,movie.with_suffix('.jpg'),movie.with_suffix('.json'),
                  root/f'{group}_review.json',root/f'{group}_plan.json']
        lines = []
        for r,panel in zip(rows,info['panels'],strict=True):
            name = r['name']
            if r['seed'] in seeds or any(r[k]!=panel[k] for k in ('name','seed','world','steps','failure')):
                raise ValueError('Duplicated or unmatched reset')
            seeds.add(r['seed'])
            files.extend(root/f'{name}_{key}.json' for key in ('mesh','actor','physics'))
            files.extend(root/name/(key+'.json') for key in ('initial','result'))
            mesh = load(root/f'{name}_mesh.json')
            if (mesh['world']!=r['world'] or mesh['seed']!=r['seed'] or mesh['station']['intersections'] or
                    mesh['palm_pad']['hits'] or mesh['palm_pad']['samples']!=r['steps']+1 or
                    not mesh['hands'] or mesh['hands']['min_mm']<=0. or r['violations']):
                raise ValueError('Inconsistent visual evidence')
            status = 'Возврат с кофе' if r['through_return'] else escape(r['failure'] or 'Нет возврата')
            lines.append(f'''<tr><td><a href="{name}/result.json">{r['seed']}</a></td>
            <td>{r['max_lift_mm']:.1f}</td><td>{r['button_mm']:.2f}</td><td>{r['dose_ms']}</td>
            <td>{r['dual_dose_ms']}</td><td>{status}</td><td><a href="{name}_mesh.json">Меши</a></td></tr>''')
        sections.append(f'''<section><h2>{group} · возврат {cohort['counts']['returns']}/{len(rows)}</h2>
        <video controls preload="none" poster="{movie.stem}.jpg" src="{movie.name}"></video>
        <table><thead><tr><th>Сцена</th><th>Подъём, мм</th><th>Кнопка, мм</th><th>Доза, мс</th>
        <th>Оба зубца, мс</th><th>Результат</th><th>Аудит</th></tr></thead><tbody>{''.join(lines)}</tbody></table></section>''')
    button = root/'clear_button.mp4'
    info = verify_movie(button,3800)
    if info['review']!=digest(root/'clear_review.json'):
        raise ValueError('Unmatched close-up')
    files += [button,button.with_suffix('.jpg'),button.with_suffix('.json')]
    html = f'''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Coforobo · Рожок без пятки</title><style>
    body{{font:16px/1.5 system-ui;color:#292821;background:#faf7ef;width:min(96%,1024px);margin:2em auto}}
    h1{{font-size:clamp(24px,4vw,48px);letter-spacing:-.04em}}section{{margin:2em auto;overflow-x:auto}}
    video,table{{width:100%;border-radius:8px}}td,th{{text-align:left;padding:.45em;border-bottom:1px solid #ccc}}a{{color:#146252}}
    </style><h1>H2 · Рожок без пятки</h1><p>Нативный MuJoCo · field4 · одинаковые веса · ×1.
    Все восемь попыток разработки. Не полный цикл: до распределения и темперовки контроллер не доходит.</p>
    <p>Порядок сцен в роликах: слева направо, сверху вниз. Чёрная панель означает, что запись уже завершилась.
    Время на обоих зубцах — когда на каждом из них было более 0,05 Н во время дозирования. Это диагностика, не паспортный предел.</p>
    {''.join(sections)}<section><h2>Кнопка · крупный план clear</h2><video controls preload="none"
    poster="clear_button.jpg" src="clear_button.mp4"></video></section></html>'''
    return html,files


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    args = p.parse_args()
    html,files = gallery(args.root)
    with (args.root/'field4.html').open('x') as out:
        out.write(html)
    bundle = args.root/'field4_view.zip'
    with ZipFile(bundle,'x',compression=ZIP_DEFLATED) as z:
        z.writestr('index.html',html)
        for f in files:
            z.write(f,f.relative_to(args.root),compress_type=ZIP_STORED if f.suffix=='.mp4' else ZIP_DEFLATED)
    with ZipFile(bundle) as z:
        if z.testzip() is not None:
            raise ValueError('Broken gallery')
    print(bundle,len(files),bundle.stat().st_size)
