import csv
from collections import Counter
from pathlib import Path
from textwrap import wrap

import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

output = Path(__file__).resolve().parent
from pathmnist_generator import LABELS, predict_with_svm
from pathmnist_gan import GANImageGenerator, read_labels, read_patches


archive64 = output.parent / "data" / "pathmnist_64.npz"
archive128 = output.parent / "data" / "pathmnist_128.npz"
for split in ("train", "val"):
    np.testing.assert_array_equal(read_labels(archive64, split), read_labels(archive128, split))
smooth_id = LABELS.index("smooth muscle")
val = np.flatnonzero(read_labels(archive128, "val") == smooth_id)
indices = np.random.default_rng(42).choice(val, size=10, replace=False)
real64 = read_patches(archive64, "val", indices)
real128 = read_patches(archive128, "val", indices)
gan64 = GANImageGenerator(output / "pathmnist-cgan-64.pt")
gan128 = GANImageGenerator(output / "pathmnist-cgan-128.pt")
assert (gan64.size, gan128.size) == (64, 128)
svm = joblib.load(output.parent / "svm_best.joblib")

sources = ("64×64 GAN", "128×128 GAN", "Real native 128×128", "Real resized 64×64")
font_dir = Path("C:/Windows/Fonts")
font = ImageFont.truetype(str(font_dir / "segoeui.ttf"), 17)
bold = ImageFont.truetype(str(font_dir / "segoeuib.ttf"), 18)
title = ImageFont.truetype(str(font_dir / "segoeui.ttf"), 27)
ink = "#292229"
panel = Image.new("RGB", (880, 1167), "#f8f6f4")
draw = ImageDraw.Draw(panel)
draw.text((24, 18), "Smooth muscle | generated at 64×64 and 128×128",
          font=title, fill=ink)
draw.text((24, 57), "First four fixed seeds and native validation patches, scored by the same SVM.",
          font=font, fill=ink)
for col, name in enumerate(sources[:3]):
    draw.text((108 + 249 * col, 100), name, font=bold, fill=ink)

rows = []
prompt = "Generate a histology patch for smooth muscle"
for row, seed in enumerate(range(100, 110)):
    images = (
        gan64.generate_image(prompt, seed), gan128.generate_image(prompt, seed),
        Image.fromarray(real128[row]), Image.fromarray(real64[row]),
    )
    predictions = [predict_with_svm(img, svm) for img in images]
    for col, source in enumerate(sources):
        prediction = predictions[col]
        rows.append((source, seed if col < 2 else "", "" if col < 2 else indices[row],
                     LABELS[smooth_id], prediction, prediction == LABELS[smooth_id]))
    if row < 4:
        y = 138 + 255 * row
        draw.text((24, y), f"Seed\n{seed}", font=font, fill=ink)
        for col, (img, prediction) in enumerate(zip(images[:3], predictions[:3])):
            x = 108 + 249 * col
            panel.paste(img.resize((198, 198), Image.Resampling.BICUBIC), (x, y))
            fill = "#28614b" if prediction == LABELS[smooth_id] else "#8a473d"
            caption = "\n".join(wrap("SVM: " + prediction, width=29))
            draw.multiline_text((x, y + 205), caption, font=font, fill=fill, spacing=0)

panel.save(output / "pathmnist-gan-resolution-comparison.png")
with (output / "pathmnist-gan-resolution-predictions.csv").open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("source", "seed", "validation_index", "intended_label", "svm_prediction", "class_match"))
    writer.writerows(rows)
for source in sources:
    distribution = Counter(row[-2] for row in rows if row[0] == source)
    print(f"{source}: {distribution[LABELS[smooth_id]]}/10 | {dict(distribution)}")
