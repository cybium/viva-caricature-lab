"""Compose the eight parallel expression renders in Style A review order."""

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from expressions import EXPRESSIONS


source, dest = map(Path, sys.argv[1:])
tile, label_height, gap = 495, 53, 3
sheet = Image.new('RGB', (4*tile + 3*gap, 2*(tile + label_height) + gap), '#c1beb9')
draw = ImageDraw.Draw(sheet)
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 28)
for i, (name, (label, _, _)) in enumerate(EXPRESSIONS.items()):
    col, row = i % 4, i // 4
    x, y = col*(tile + gap), row*(tile + label_height + gap)
    with Image.open(source / f'{name}.png') as img:
        sheet.paste(img.resize((tile, tile), Image.Resampling.LANCZOS), (x, y))
    draw.rectangle((x, y + tile, x + tile - 1, y + tile + label_height - 1), fill='#e1ded8')
    draw.text((x + tile/2, y + tile + label_height/2), label, fill='#282625', font=font, anchor='mm')
dest.parent.mkdir(parents=True, exist_ok=True)
sheet.save(dest)
