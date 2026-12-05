"""用联赛截图验证“我方几号 / 敌方对应几号”的识别逻辑，并输出标注图。"""
import glob
import os
import re
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, '/Users/tockm/PycharmProjects/Clash-of-Clans-Assistant')
from bot.features.clan_war_league import ClanWarLeague

SRC = '/Users/tockm/PycharmProjects/Clash-of-Clans-Assistant/screenshots/ls'
OUT = '/Users/tockm/PycharmProjects/Clash-of-Clans-Assistant/screenshots/ls_annotated'
FONT = '/System/Library/Fonts/Hiragino Sans GB.ttc'
os.makedirs(OUT, exist_ok=True)


class Ctx:
    pass


ctx = Ctx()
ctx.flags = {}
league = ClanWarLeague(ctx)


def load(path):
    im = cv2.imread(path)
    return cv2.resize(im, (1280, 576), interpolation=cv2.INTER_AREA)


def draw(base_bgr, items, title):
    """items: [(x, y, w, h, text, color)]，序号画在左侧空白处，用边框连到行号上。"""
    img = base_bgr.copy()
    font_small = ImageFont.truetype(FONT, 15)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for x, y, w, h, text, color in items:
        cy = y + h // 2
        d.rectangle([x, y, x + w, y + h], outline=color, width=2)
        d.line([150, cy, x, cy], fill=color, width=1)
        d.rectangle([112, cy - 12, 148, cy + 12], fill=(0, 0, 0))
        d.text((119, cy - 9), text, font=font_small, fill=(255, 255, 0))
    pil = pil.resize((1600, 720), Image.LANCZOS)
    d = ImageDraw.Draw(pil)
    font = ImageFont.truetype(FONT, 26)
    d.rectangle([0, 0, 1600, 42], fill=(0, 0, 0))
    d.text((12, 7), title, font=font, fill=(255, 255, 0))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


summary = []

# ---------- 我方战队 ----------
for path in sorted(glob.glob(os.path.join(SRC, 'OurTeam_*.png'))):
    name = os.path.basename(path)
    expect = int(re.search(r'OurTeam_(\d+)', name).group(1))
    v = load(path)

    green = league._detect_green_row(v)
    rows = league._detect_row_numbers(v)
    ocred = [(cy, box, league._ocr_slot(v, box)[0]) for cy, box in rows]
    fitted = league._fit_slots(ocred)

    detected = None
    if green is not None:
        detected = league._read_own_slot(v, green)

    ok = (detected == expect)
    items = []
    if green is not None:
        x, y, w, h = green
        items.append((x, y, w, h, f'ME={detected}', (0, 0, 255)))
    for cy, box, val in ocred:
        shown = fitted.get(cy, val) if fitted else val
        items.append((box[0], box[1], box[2], box[3], str(shown), (255, 0, 0)))
    title = f'{name}  绿色行识别={detected}  文件名={expect}  {"一致" if ok else "不一致"}'
    out = draw(v, items, title)
    cv2.imwrite(os.path.join(OUT, name), out)
    summary.append((name, f'我方={detected}', f'文件名={expect}', '一致' if ok else '不一致'))
    print(f'{name}: 绿行={green} 检测行号={[(c, b, val) for c, b, val in ocred]} 拟合={fitted} -> 我方={detected} / 标注={expect} {"OK" if ok else "MISMATCH"}')

# ---------- 敌方战队 ----------
for path in sorted(glob.glob(os.path.join(SRC, 'EnemyTeam_*.png'))):
    name = os.path.basename(path)
    m = re.search(r'EnemyTeam_(\d+)-(\d+)', name)
    lo, hi = int(m.group(1)), int(m.group(2))
    v = load(path)

    rows = league._detect_enemy_row_numbers(v)
    ocred = [(cy, box, league._ocr_row_slot(v, box)) for cy, box in rows]
    fitted = league._fit_slots(ocred)
    shown = [(cy, box, (fitted.get(cy) if fitted else val), val)
             for cy, box, val in ocred]

    nums = [s for _, _, s, _ in shown]
    label_ok = (not nums) or (min(nums) >= lo and max(nums) <= hi)
    items = []
    for cy, box, slot, raw in shown:
        items.append((box[0], box[1], box[2], box[3],
                      str(slot), (0, 0, 255)))
    title = (f'{name}  识别={nums}  文件名范围={lo}-{hi}  '
             f'{"在范围内" if label_ok else "超出范围"}')
    out = draw(v, items, title)
    cv2.imwrite(os.path.join(OUT, name), out)
    summary.append((name, f'敌方识别={nums}', f'文件={lo}-{hi}',
                    '在范围内' if label_ok else '超出范围'))
    print(f'{name}: 框={[(c, b) for c, b in rows]} 原始OCR={[val for _, _, val in ocred]} 拟合={fitted} -> {nums}')

print('\n===== 汇总 =====')
for row in summary:
    print('  ', ' | '.join(row))
