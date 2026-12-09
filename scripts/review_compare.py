"""Compose local owner-reference comparisons from downloaded CI PNGs."""

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


workspace, run = map(Path, sys.argv[1:])
styles = workspace / 'Review App/05 Style A Variations'
hero = styles / 'V4_clay_gameview.png'
style_a = workspace / 'Review App/04 Style Frames/styleA_caricature.png'
expressions = styles / 'V4_clay_expressions.png'
font = ImageFont.load_default(size=22)


def fit(path, size, crop=None):
    with Image.open(path) as image:
        image = image.convert('RGB')
        if crop:
            image = image.crop(tuple(round(v * dim) for v, dim in zip(crop, image.size * 2)))
        return ImageOps.contain(image, size, Image.Resampling.LANCZOS)


def compare(rows, size, output):
    w, h = size
    result = Image.new('RGB', (2*w+3, len(rows)*(h+40)), '#e7e3dd')
    draw = ImageDraw.Draw(result)
    for i, (ref, crop, render, caption) in enumerate(rows):
        y = (h+40)*i
        for x, p, region, label in ((0, ref, crop, f'Reference | {caption}'),
                                     (w+3, render, None, f'CI {run.name} | {caption}')):
            draw.text((x+13, y+9), label, font=font, fill='#282522')
            picture = fit(p, size, region)
            result.paste(picture, (x+(w-picture.width)//2, y+40+(h-picture.height)//2))
    result.save(run / output)


compare([
    (hero, (0, .10, 1, .66), run/'shot-stern/stern.png', 'V4 gameview / stern'),
    (style_a, (0, .095, 1, .70), run/'shot-three_quarter/three_quarter.png', 'Style A / three-quarter'),
    (expressions, (0, .5, .25, .95), run/'shot-laugh/laugh.png', 'V4 laugh'),
], (560, 550), 'reference_vs_render.png')
sheet = run / 'expression-sheet-v4_clay_hybrid/expressions.png'
if sheet.is_file():
    compare([(expressions, None, sheet, 'Eight expressions')],
            (940, 530), 'reference_vs_expressions.png')
