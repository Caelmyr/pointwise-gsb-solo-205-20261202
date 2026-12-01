"""Synthetic snow-block section photographed separately before and after settling."""

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from .frame import Frame, Scene


TRAINING_SOURCE = "snowsection-workbench-ns01-v1"
TRAINING_LABEL = "Cold-room block · NS-01"
WIDTH, HEIGHT = 720, 504
PITCH_MM = .24
LEFT, RIGHT = 80, 645


@dataclass(frozen=True)
class Exposure:
    name: str
    mode: str
    stage: str
    timestamp: str
    seed: int
    offset: tuple[int, int]
    holes: tuple[tuple[int, int, int, int], ...] = ()


EXPOSURES = (
    Exposure("Before · transmitted", "transmitted", "before", "2026-10-21T09:10:00Z", 19, (0, 0),
             ((324, 211, 342, 253), (485, 331, 497, 362))),
    Exposure("Before · raking", "raking", "before", "2026-10-21T09:14:00Z", 71, (0, 0),
             ((224, 265, 241, 310), (517, 207, 529, 227))),
    Exposure("After · transmitted", "transmitted", "after", "2026-10-21T11:22:00Z", 121, (4, -3),
             ((306, 239, 318, 257),)),
    Exposure("After · raking", "raking", "after", "2026-10-21T11:27:00Z", 222, (4, -3),
             ((504, 280, 519, 307), (183, 214, 191, 226))),
)


def horizons(settled):
    x = np.arange(WIDTH, dtype=float)
    roll = 6 * np.sin((x-95) / 83) + 3 * np.sin((x+19) / 31)
    shallow = np.exp(-((x-492) / 59)**2)
    thick = np.exp(-((x-208) / 93)**2)
    adjustment = float(settled)
    roof = 89 + roll + adjustment * (13 + 5*shallow)
    powder = 149 + .80*roll + 3*np.sin(x/49) + adjustment * (9 + 3*shallow)
    shoulder = 187 + .55*roll + 3*np.sin((x-42)/70) + adjustment * 5
    lens_top = 223 + .92*roll + 5*np.sin((x-29)/51) - 3*shallow + adjustment * 3
    lens_base = lens_top + 7 + 12*thick + 2.6*np.sin(x/70)**2 - adjustment * (2+2*thick)
    bed = 357 + .70*roll + 8*np.sin((x-15)/114) + adjustment * (1 + shallow)
    base = 424 + 2*np.cos(x/105)
    return tuple(np.rint(line).astype(int) for line in (roof, powder, shoulder, lens_top, lens_base, bed, base))


def _grain_relief(random, shape, yy, xx):
    field = np.zeros(shape, dtype=float)
    for count, size, strength in ((630, .7, 9), (310, 1.45, 21), (130, 2.5, 39)):
        y = random.integers(98, 424, count)
        x = random.integers(LEFT+3, RIGHT-3, count)
        impulses = np.zeros(shape, dtype=float)
        weights = random.uniform(.6, 1.3, count)
        np.add.at(impulses, (y, x), weights)
        relief = gaussian_filter(impulses, size) * (2*np.pi*size**2)
        field += strength * relief
    structure = gaussian_filter(random.normal(0, 1, shape), .8) * 8
    long_rime = np.sin((xx+yy*.47)/16.5)*1.9 + np.sin((yy-xx*.11)/4.75)*1.15
    return field, structure + long_rime


def _move(array, offset, outside):
    dx, dy = offset
    if dx == dy == 0:
        return array
    dest = np.broadcast_to(np.asarray(outside, dtype=array.dtype), array.shape).copy()
    x = slice(max(0, -dx), min(WIDTH, WIDTH-dx))
    y = slice(max(0, -dy), min(HEIGHT, HEIGHT-dy))
    dest[slice(max(0,dy),min(HEIGHT,HEIGHT+dy)),slice(max(0,dx),min(WIDTH,WIDTH+dx))] = array[y,x]
    return dest


def _ruler(canvas, offset):
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    dx, dy = offset
    ink = (193, 222, 238)
    font = ImageFont.load_default(size=12)
    draw.line((50+dx, 81+dy, 50+dx, 429+dy), fill=(195, 219, 232), width=1)
    for y in range(84, 425, 12):
        length = 13 if (y-84) % 48 == 0 else 6
        draw.line((50+dx-length, y+dy, 50+dx, y+dy), fill=ink, width=1)
        if length == 13:
            draw.text((11+dx,y+dy-7),f"{(y-84)*PITCH_MM:.0f}",fill=ink,font=font)
    draw.text((23+dx, 60+dy), "mm", fill=ink, font=font)
    draw.text((80,458), "NS-01  /  SYNTHETIC SNOW SECTION", fill=(185,209,225),
              font=ImageFont.load_default(size=14))
    draw.line((535,466,635,466), fill=ink, width=1)
    draw.line((535,459,535,471), fill=ink, width=1)
    draw.line((635,459,635,471), fill=ink, width=1)
    draw.text((564, 470), "24 mm", fill=ink, font=font)
    return np.array(image)


def _render(exposure):
    sky = (30, 46, 61)
    y, x = np.indices((HEIGHT, WIDTH))
    lines = horizons(exposure.stage == "after")
    roof, powder, shoulder, lens_top, lens_base, bed, base = lines
    specimen = (x>=LEFT) & (x<RIGHT) & (y>=roof) & (y<base)
    if exposure.mode == "transmitted":
        palette = ((226,235,245),(171,192,214),(203,222,237),(75,111,144),(184,213,229),(135,167,191))
    else:
        palette = ((236,245,249),(185,208,225),(216,230,242),(98,137,169),(201,220,232),(156,182,200))
    image = np.empty((HEIGHT, WIDTH, 3), dtype=float)
    image[:] = sky
    for top,bottom,colour in zip(lines[:-1],lines[1:],palette,strict=True):
        chosen = specimen & (y>=top) & (y<bottom)
        image[chosen] = colour
    rng = np.random.default_rng(exposure.seed)
    grain, micro = _grain_relief(rng, specimen.shape, y, x)
    fine = (y>=powder) & (y<lens_top)
    coarse = (y>=lens_base) & (y<bed)
    texture = micro + grain*np.where(coarse,1.18,np.where(fine,.68,.4))
    if exposure.mode == "raking":
        shadow = _move(grain,(2,1),0)
        texture -= .90 * shadow
        highlight = 8 * np.exp(-((x-554)/85)**2 - ((y-171)/62)**2)
        texture += highlight
    else:
        texture -= .43 * grain
        texture += 2.8*np.cos(y/23)
    texture += ((x-350)/WIDTH)*5 + ((y-260)/HEIGHT)*-5
    image += (texture*specimen)[...,None]
    image = _move(np.rint(np.clip(image,0,255)).astype("uint8"), exposure.offset, sky)
    valid = _move(np.ones(specimen.shape, dtype=bool), exposure.offset, False)
    for a,b,c,d in exposure.holes:
        valid[b:d,a:c] = False
    return _ruler(image, exposure.offset), valid


def _png(array):
    result = BytesIO()
    Image.fromarray(array).save(result, "PNG", compress_level=6)
    return result.getvalue()


def survey_frames():
    frames = []
    for view in EXPOSURES:
        data, keep = _render(view)
        cards = Scene.read({
            "name": view.name, "captured_at": view.timestamp,
            "instrument": "NS-01 procedural section camera", "orientation": "upright",
            "light_mode": view.mode, "stage": view.stage, "specimen_kind": "snow-section",
            "specimen_part": "cut-face", "mm_per_pixel": PITCH_MM,
            "notes": "Synthetic packed-snow section. Separate exposures and detector masks; after the simulated settling step.",
        }, synthetic=True)
        frames.append(Frame(data, keep, cards, _png(data), _png(keep.astype("uint8")*255)))
    return frames
