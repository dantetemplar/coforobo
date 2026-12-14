"""Local gallery for the complete refinery cohort. No simulation or cherry-picking."""
import argparse
from html import escape
from pathlib import Path

from coforobo.perception.dino_encoder import digest
from experiments.grip.refined_manifest import verify as inputs
from experiments.common.stable_receipt import verify
from experiments.common.stable_review import load
from experiments.stable.review_screened import exposure_violation,shell_violation


STYLE = """
body{font:16px/1.5 system-ui;background:#f8f5ee;color:#282522;margin:3vw auto;width:min(94%,1150px)}
h1{font-size:clamp(24px,4vw,48px);letter-spacing:-.04em;margin-bottom:0}h2{font-size:22px}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(445px,100%),1fr));gap:16px}
article{background:white;border:1px solid #dcd5c9;border-radius:12px;padding:15px}
video{width:100%;border-radius:8px}a{color:#23584e}small{color:#655446}
.ok{color:#166441}.fail{color:#97372a}.wait{color:#895110}summary{cursor:pointer}
"""


def verdict(root,entry,plan,review,index):
    name = entry['trial']
    folder = root/name
    if not entry['success']:
        return 'fail',entry['failure']
    steel, = load(root/(name+'_steel.json'))['records']
    prox, = load(root/(name+'_prox.json'))['records']
    if (any(r['world']!=entry['hash'] or r['samples']!=entry['samples'] for r in (steel,prox))
            or prox['packets']!=digest(folder/'packets.npz') or digest(folder/'world.npz')!=entry['hash']):
        raise ValueError('Different audit input')
    if steel['hit_count'] or load(folder/'clearance.json')['intersections']:
        return 'fail','Пересечение видимых поверхностей'
    if shell_violation(load(folder/'shell.json')) or exposure_violation(root,folder,entry):
        return 'fail','Нарушение контакта на сохранённых кадрах'
    if prox['violations']:
        return 'fail',f"Зазор {prox['max_gap_mm']:.5f} мм при нагрузке; превышение в {prox['violations']} отсчётах"
    receipt = root/(name+'_receipt.json')
    if not receipt.exists():
        return 'wait','Ожидает полного подтверждения'
    if load(receipt)!=verify(root,plan,review,index):
        raise ValueError('Changed video or replay evidence')
    return 'ok','Подтверждён в разработке'


def page(root):
    if inputs(root,'refinery')!=load(root/'refinery_inputs.json'):
        raise ValueError('Different paired inputs')
    cards = []
    for i in range(4):
        for group in ('refinery0','refinery1'):
            plan,review = [root/f'{group}_{s}.json' for s in ('plan','review')]
            cfg,data = load(plan),load(review)
            if data['plan']!=digest(plan) or [r['seed'] for r in data['records']]!=cfg['seeds'] or len(cfg['seeds'])!=4:
                raise ValueError('Different plan')
            row = data['records'][i]
            name = row['trial']
            if name!=group+'_'+str(i):
                raise ValueError('Unmatched trial')
            state,label = verdict(root,row,plan,review,i)
            detail = ''
            if state=='ok':
                result = load(root/name/'result.json')
                detail = f'''<video controls preload="none" poster="{name}/cycle.jpg" src="{name}/cycle.mp4"></video>
                <p>Пик {result['peak_N']:.2f} Н · смещение до {result['max_offset_mm']:.3f} мм ·
                наклон до {result['max_tilt_deg']:.3f}° · хват без разрывов {result['hold']['samples']/1000:.3f} с</p>
                <a href="{name}/section.mp4">Разрез таблетки</a> · <a href="{name}_receipt.json">Проверки видео и replay</a> ·
                <a href="{name}_prox.json">Фаланга</a> · <a href="{name}_exposures.json">Контакты</a>'''
            cards.append(f'''<article><small>Сцена {row['seed']} · {escape(cfg['hand'])} · {row['samples']/1000:.3f} с</small>
            <h2 class="{state}">{escape(label)}</h2>{detail}<p><a href="{name}/result.json">{name} · физический арбитр до проверки геометрии</a></p></article>''')
    return f'''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Coforobo · H2 · refinery</title><style>{STYLE}</style><h1>Coforobo / H2</h1>
    <p>Нативный MuJoCo 4.1 · запись ×1 · все восемь попыток разработки, без повторов. Не приёмка и не WBC-Mjlab.</p>
    <p>Одинаковые стартовые сцены. Справа на широком экране — версия с дополнительной обученной поправкой захвата темпера.
    Живые стереокадры могут различаться. Зазор нагруженного пальца свыше 0,25 мм означает незачёт.</p>
    <main>{''.join(cards)}</main></html>'''


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('name',choices=['refinery_snapshot.html','refinery_final.html'])
    args = p.parse_args()
    result = page(args.root)
    if args.name=='refinery_final.html' and ('class="wait"' in result or not (args.root/'refinery_proximal.json').exists()):
        raise ValueError('Cohort still pending')
    with (args.root/args.name).open('x') as out:
        out.write(result)
