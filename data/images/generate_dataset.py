"""
Generate a synthetic, labeled image dataset for the vision model.

No real-world "photo of a car problem" dataset is freely available to
download, so - following the same philosophy as the text dataset - we draw
our own labeled images procedurally with PIL: simplified dashboard
warning-light icons (battery, check engine, oil pressure, brake, ABS,
coolant temperature, tire pressure, seatbelt, fuel) plus two "visible damage"
categories (a fluid leak puddle, a frayed serpentine belt).

Every image gets randomized position, scale, rotation, color jitter, and
background noise, so the classification task is genuinely non-trivial - a
model has to learn the *shape* of each icon, not just memorize one fixed
picture per class.

Class names match issue "key"s in data/text/generate_dataset.py's
VISUAL_ISSUES list one-to-one - advisor.py relies on that to hand a photo's
predicted class straight to the text model as a diagnosis prompt.

Output: data/images/raw/<class_name>/img_0000.png, img_0001.png, ...
"""

import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

random.seed(7)
np.random.seed(7)

IMG_SIZE = 64
IMAGES_PER_CLASS = 450
OUT_DIR = Path(__file__).parent / "raw"

# Dashboard-icon classes render on a dark instrument-cluster-like background.
DASHBOARD_CLASSES = [
    "battery_light", "check_engine_light", "oil_pressure_light", "brake_warning_light",
    "abs_warning_light", "coolant_temp_warning", "tire_pressure_light",
    "seatbelt_warning_light", "fuel_low_light",
]
# Damage classes render on a lighter "underneath the car / engine bay" background.
DAMAGE_CLASSES = ["visible_leak", "frayed_belt"]

BASE_COLORS = {
    "battery_light": (235, 60, 60),
    "check_engine_light": (235, 170, 40),
    "oil_pressure_light": (235, 60, 60),
    "brake_warning_light": (235, 60, 60),
    "abs_warning_light": (235, 170, 40),
    "coolant_temp_warning": (235, 60, 60),
    "tire_pressure_light": (235, 170, 40),
    "seatbelt_warning_light": (235, 60, 60),
    "fuel_low_light": (235, 170, 40),
}


def jitter_color(rgb, amount=25):
    return tuple(max(0, min(255, c + random.randint(-amount, amount))) for c in rgb)


def make_background(is_dashboard: bool):
    if is_dashboard:
        base = np.random.normal(loc=(18, 20, 24), scale=6, size=(IMG_SIZE, IMG_SIZE, 3))
    else:
        base = np.random.normal(loc=(120, 118, 112), scale=10, size=(IMG_SIZE, IMG_SIZE, 3))
    base = np.clip(base, 0, 255).astype(np.uint8)
    return Image.fromarray(base, mode="RGB")


def new_icon_layer():
    return Image.new("RGBA", (IMG_SIZE, IMG_SIZE), (0, 0, 0, 0))


# --- one draw function per dashboard icon, all centered on (cx, cy) with a
# `u` unit size (so `scale` just multiplies u) ---

def draw_battery(draw, cx, cy, u, color):
    w, h = u * 1.6, u * 1.0
    draw.rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], outline=color, width=2)
    draw.rectangle([cx - w / 6, cy - h / 2 - u * 0.15, cx + w / 6, cy - h / 2], fill=color)
    draw.line([cx - w * 0.28, cy - h * 0.15, cx - w * 0.28, cy + h * 0.15], fill=color, width=2)
    draw.line([cx - w * 0.38, cy, cx - w * 0.18, cy], fill=color, width=2)
    draw.line([cx + w * 0.18, cy, cx + w * 0.38, cy], fill=color, width=2)


def draw_check_engine(draw, cx, cy, u, color):
    w, h = u * 1.4, u * 0.9
    draw.rounded_rectangle([cx - w / 2, cy - h / 4, cx + w / 2, cy + h / 2], radius=int(u * 0.15), outline=color, width=2)
    draw.arc([cx - w * 0.35, cy - h * 0.75, cx + w * 0.05, cy - h * 0.05], 200, 340, fill=color, width=2)
    draw.arc([cx - w * 0.05, cy - h * 0.75, cx + w * 0.35, cy - h * 0.05], 200, 340, fill=color, width=2)
    for dx in (-w * 0.35, 0, w * 0.35):
        draw.line([cx + dx, cy + h / 2, cx + dx, cy + h / 2 + u * 0.2], fill=color, width=2)


def draw_oil_can(draw, cx, cy, u, color):
    draw.polygon([
        (cx, cy - u * 0.9),
        (cx - u * 0.45, cy - u * 0.1),
        (cx - u * 0.45, cy + u * 0.5),
        (cx + u * 0.45, cy + u * 0.5),
        (cx + u * 0.45, cy - u * 0.1),
    ], outline=color, width=2)
    draw.text((cx - u * 0.25, cy), "oil", fill=color)


def draw_brake(draw, cx, cy, u, color):
    draw.ellipse([cx - u * 0.8, cy - u * 0.8, cx + u * 0.8, cy + u * 0.8], outline=color, width=2)
    draw.line([cx, cy - u * 0.4, cx, cy + u * 0.15], fill=color, width=3)
    draw.ellipse([cx - u * 0.06, cy + u * 0.35, cx + u * 0.06, cy + u * 0.47], fill=color)


def draw_abs(draw, cx, cy, u, color):
    draw.ellipse([cx - u * 0.85, cy - u * 0.85, cx + u * 0.85, cy + u * 0.85], outline=color, width=2)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    draw.text((cx - u * 0.55, cy - u * 0.3), "ABS", fill=color, font=font)


def draw_coolant_temp(draw, cx, cy, u, color):
    draw.rounded_rectangle([cx - u * 0.15, cy - u * 0.9, cx + u * 0.15, cy + u * 0.3], radius=int(u * 0.15), outline=color, width=2)
    draw.ellipse([cx - u * 0.28, cy + u * 0.15, cx + u * 0.28, cy + u * 0.7], outline=color, width=2)
    for i in range(3):
        y = cy - u * 0.9 + u * 0.9 * (2 - i) / 2.2
        draw.line([cx - u * 0.5, y, cx + u * 0.5, y], fill=color, width=1)


def draw_tire_pressure(draw, cx, cy, u, color):
    draw.arc([cx - u * 0.8, cy - u * 0.8, cx + u * 0.8, cy + u * 0.8], 30, 330, fill=color, width=3)
    draw.line([cx, cy - u * 0.35, cx, cy + u * 0.1], fill=color, width=2)
    draw.ellipse([cx - u * 0.05, cy + u * 0.25, cx + u * 0.05, cy + u * 0.35], fill=color)


def draw_seatbelt(draw, cx, cy, u, color):
    draw.ellipse([cx - u * 0.25, cy - u * 0.9, cx + u * 0.25, cy - u * 0.4], outline=color, width=2)
    draw.line([cx, cy - u * 0.4, cx, cy + u * 0.6], fill=color, width=2)
    draw.line([cx - u * 0.55, cy - u * 0.5, cx + u * 0.35, cy + u * 0.7], fill=color, width=3)


def draw_fuel(draw, cx, cy, u, color):
    draw.rectangle([cx - u * 0.4, cy - u * 0.3, cx + u * 0.15, cy + u * 0.6], outline=color, width=2)
    draw.line([cx + u * 0.15, cy - u * 0.1, cx + u * 0.5, cy - u * 0.3], fill=color, width=2)
    draw.arc([cx + u * 0.35, cy - u * 0.5, cx + u * 0.6, cy - u * 0.2], 0, 360, fill=color, width=2)


DASHBOARD_DRAW_FUNCS = {
    "battery_light": draw_battery,
    "check_engine_light": draw_check_engine,
    "oil_pressure_light": draw_oil_can,
    "brake_warning_light": draw_brake,
    "abs_warning_light": draw_abs,
    "coolant_temp_warning": draw_coolant_temp,
    "tire_pressure_light": draw_tire_pressure,
    "seatbelt_warning_light": draw_seatbelt,
    "fuel_low_light": draw_fuel,
}


def draw_visible_leak(bg: Image.Image):
    draw = ImageDraw.Draw(bg)
    leak_color = random.choice([(35, 30, 25), (60, 110, 70), (200, 120, 40), (110, 30, 30)])
    cx, cy = random.randint(20, 44), random.randint(24, 48)
    rx, ry = random.randint(10, 20), random.randint(6, 12)
    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=jitter_color(leak_color, 15))
    for _ in range(random.randint(2, 5)):
        ox, oy = cx + random.randint(-rx, rx), cy + random.randint(-ry, ry)
        draw.ellipse([ox - 2, oy - 1, ox + 2, oy + 1], fill=jitter_color(leak_color, 15))
    return bg


def draw_frayed_belt(bg: Image.Image):
    draw = ImageDraw.Draw(bg)
    cx, cy = IMG_SIZE // 2 + random.randint(-6, 6), IMG_SIZE // 2 + random.randint(-6, 6)
    r = random.randint(18, 24)
    draw.ellipse([cx - r, cy - r * 0.6, cx + r, cy + r * 0.6], outline=(20, 20, 20), width=5)
    for _ in range(random.randint(4, 8)):
        angle = random.uniform(0, 2 * math.pi)
        px = cx + r * 0.9 * math.cos(angle)
        py = cy + r * 0.55 * math.sin(angle)
        draw.line([px - 2, py - 2, px + 2, py + 2], fill=(210, 205, 195), width=1)
        draw.line([px - 2, py + 2, px + 2, py - 2], fill=(210, 205, 195), width=1)
    return bg


def generate_dashboard_image(class_name: str):
    bg = make_background(is_dashboard=True)
    icon_layer = new_icon_layer()
    draw = ImageDraw.Draw(icon_layer)

    cx = IMG_SIZE / 2 + random.uniform(-6, 6)
    cy = IMG_SIZE / 2 + random.uniform(-6, 6)
    u = 14 * random.uniform(0.8, 1.2)
    color = jitter_color(BASE_COLORS[class_name])

    DASHBOARD_DRAW_FUNCS[class_name](draw, cx, cy, u, color)

    angle = random.uniform(-15, 15)
    icon_layer = icon_layer.rotate(angle, resample=Image.BICUBIC, center=(cx, cy))

    composited = Image.alpha_composite(bg.convert("RGBA"), icon_layer).convert("RGB")
    return composited


def generate_damage_image(class_name: str):
    bg = make_background(is_dashboard=False)
    if class_name == "visible_leak":
        return draw_visible_leak(bg)
    return draw_frayed_belt(bg)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_classes = DASHBOARD_CLASSES + DAMAGE_CLASSES

    for class_name in all_classes:
        class_dir = OUT_DIR / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for i in range(IMAGES_PER_CLASS):
            if class_name in DASHBOARD_CLASSES:
                img = generate_dashboard_image(class_name)
            else:
                img = generate_damage_image(class_name)
            img.save(class_dir / f"img_{i:04d}.png")
        print(f"Generated {IMAGES_PER_CLASS} images for class '{class_name}'")

    total = len(all_classes) * IMAGES_PER_CLASS
    print(f"\nDone. {total} images across {len(all_classes)} classes in {OUT_DIR}")


if __name__ == "__main__":
    main()
