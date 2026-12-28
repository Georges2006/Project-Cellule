import csv
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from medmnist import PathMNIST

from pathmnist_generator import LABELS, ImageGenerator, predict_with_svm


output = Path(__file__).resolve().parent
generator = ImageGenerator(output / "pathmnist-cvae-64.pt")
svm = joblib.load(output.parent / "svm_best.joblib")
validation = PathMNIST(split="val", size=64, root=str(output.parent / "data"))
reference_rng = np.random.default_rng(42)
seeds = range(100, 110)

font_path = Path("C:/Windows/Fonts/segoeui.ttf")
font = ImageFont.truetype(str(font_path), 16)
title_font = ImageFont.truetype(str(font_path), 22)
bold = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 17)
paper = "#f8f6f4"
ink = "#292229"


def draw_patch(canvas, draw, image, x, y, size, prediction, seed=None, match=None):
    preview = image.resize((size, size), Image.Resampling.BICUBIC)
    canvas.paste(preview, (x, y))
    if seed is not None:
        draw.text((x, y + size + 5), f"Seed {seed}", fill=ink, font=font)
        color = "#28614b" if match else "#8a473d"
        line = "SVM: " + prediction
        words = line.split()
        lines = [""]
        for word in words:
            candidate = " ".join(filter(None, (lines[-1], word)))
            if draw.textlength(candidate, font=font) > size and lines[-1]:
                lines.append(word)
            else:
                lines[-1] = candidate
        draw.multiline_text((x, y + size + 24), "\n".join(lines),
                            fill=color, font=font, spacing=1)


sheet = Image.new("RGB", (906, 2180), paper)
draw = ImageDraw.Draw(sheet)
draw.text((24, 21), "PathMNIST | generated patches and SVM predictions",
          fill=ink, font=title_font)
draw.text((24, 55), "Three fixed seeds shown per class. Match counts use all ten seeds.",
          fill=ink, font=font)
draw.text((682, 84), "Real validation reference", fill=ink, font=font)
rows = []
smooth_images = []
for index, label in enumerate(LABELS):
    prompt = f"Generate a histology patch for {label}"
    samples = []
    for seed in seeds:
        image = generator.generate_image(prompt, seed)
        prediction = predict_with_svm(image, svm)
        samples.append((image, seed, prediction))
        rows.append((label, prompt, seed, prediction, prediction == label))
    matches = sum(prediction == label for _, _, prediction in samples)
    y = 110 + index * 227
    draw.text((24, y), f"{label.capitalize()}  ({matches}/10)", fill=ink, font=bold)
    for column, (image, seed, prediction) in enumerate(samples[:3]):
        draw_patch(sheet, draw, image, 24 + column * 217, y + 29, 128,
                   prediction, seed, prediction == label)
    indices = np.flatnonzero(validation.labels.ravel() == index)
    reference = Image.fromarray(validation.imgs[reference_rng.choice(indices)])
    draw_patch(sheet, draw, reference, 682, y + 29, 128, None)
    draw.line((24, y + 220, 880, y + 220), fill="#ddd5d6")
    if label == "smooth muscle":
        smooth_images = samples[:3] + [(reference, None, None)]
    print(f"{label}: {matches}/10 | {Counter(p for _, _, p in samples)}")

sheet.save(output / "pathmnist-class-comparison.png")
smooth = Image.new("RGB", (870, 355), paper)
draw = ImageDraw.Draw(smooth)
draw.text((22, 18), "Smooth muscle | generated samples and a real reference",
          fill=ink, font=title_font)
for column, (image, seed, prediction) in enumerate(smooth_images):
    x = 22 + 211 * column
    draw.text((x, 59), "Generated" if seed is not None else "Real validation patch",
              fill=ink, font=bold)
    draw_patch(smooth, draw, image, x, 87, 190, prediction, seed,
               prediction == "smooth muscle")
smooth.save(output / "pathmnist-smooth-muscle-comparison.png")
with (output / "pathmnist-predictions.csv").open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("intended_class", "prompt", "seed", "svm_prediction", "class_match"))
    writer.writerows(rows)
print(f"Overall: {sum(row[-1] for row in rows)}/{len(rows)}")
