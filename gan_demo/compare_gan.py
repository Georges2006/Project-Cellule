import csv
from collections import Counter
from pathlib import Path

import joblib
from medmnist import PathMNIST
import numpy as np
from PIL import Image, ImageDraw, ImageFont

output = Path(__file__).resolve().parent
from pathmnist_generator import LABELS, ImageGenerator, predict_with_svm
from pathmnist_gan import GANImageGenerator


svm = joblib.load(output.parent / "svm_best.joblib")
gan = GANImageGenerator()
vae = ImageGenerator(output / "pathmnist-cvae-64.pt")
validation = PathMNIST(split="val", size=64, root=str(output.parent / "data"))

label = "smooth muscle"
prompt = f"Generate a histology patch for {label}"
val_indices = np.flatnonzero(validation.labels.ravel() == LABELS.index(label))
references = np.random.default_rng(42).choice(val_indices, size=10, replace=False)
comparison_rows = []
results = []
for seed, val_index in zip(range(100, 110), references):
    images = (
        vae.generate_image(prompt, seed),
        gan.generate_image(prompt, seed),
        Image.fromarray(validation.imgs[val_index]),
    )
    predictions = [predict_with_svm(img, svm) for img in images]
    comparison_rows.append((images, predictions))
    for model, prediction in zip(("VAE", "conditional GAN", "real validation"), predictions):
        source_id = val_index if model == "real validation" else seed
        results.append((model, label, source_id, prediction, prediction == label))

for row_label in LABELS:
    if row_label == label:
        continue
    for seed in range(100, 110):
        generated = gan.generate_image(f"Generate a histology patch for {row_label}", seed)
        prediction = predict_with_svm(generated, svm)
        results.append(("conditional GAN", row_label, seed, prediction, prediction == row_label))

font_dir = Path("C:/Windows/Fonts")
font = ImageFont.truetype(str(font_dir / "segoeui.ttf"), 17)
bold = ImageFont.truetype(str(font_dir / "segoeuib.ttf"), 18)
title = ImageFont.truetype(str(font_dir / "segoeui.ttf"), 28)
ink = "#292229"
paper = "#f8f6f4"
panel = Image.new("RGB", (880, 913), paper)
draw = ImageDraw.Draw(panel)
draw.text((24, 18), "Smooth muscle | VAE, conditional GAN, and real patches",
          font=title, fill=ink)
draw.text((24, 57), "First three fixed seeds, with predictions from the same saved SVM.",
          font=font, fill=ink)
for col, name in enumerate(("VAE generated", "GAN generated", "Real validation")):
    draw.text((108 + 249 * col, 100), name, font=bold, fill=ink)
for row, (images, predictions) in enumerate(comparison_rows[:3]):
    y = 138 + 255 * row
    draw.text((24, y), f"Seed\n{100 + row}", font=font, fill=ink)
    for col, (img, prediction) in enumerate(zip(images, predictions)):
        x = 108 + 249 * col
        panel.paste(img.resize((198, 198), Image.Resampling.BICUBIC), (x, y))
        fill = "#28614b" if prediction == label else "#8a473d"
        caption = "SVM: " + prediction
        if draw.textlength(caption, font=font) > 235:
            caption = "SVM:\n" + prediction
        draw.multiline_text((x, y + 205), caption, font=font, fill=fill, spacing=0)
panel.save(output / "pathmnist-gan-smooth-muscle.png")

with (output / "pathmnist-gan-predictions.csv").open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("model", "intended_class", "seed_or_validation_index",
                     "svm_prediction", "class_match"))
    writer.writerows(results)
for model in ("VAE", "conditional GAN", "real validation"):
    counts = Counter(row[3] for row in results if row[:2] == (model, label))
    print(f"{model}, {label}: {counts[label]}/10 | {dict(counts)}")
gan_rows = [row for row in results if row[0] == "conditional GAN"]
for row_label in LABELS:
    hits = sum(row[-1] for row in gan_rows if row[1] == row_label)
    print(f"GAN, {row_label}: {hits}/10")
print(f"GAN overall: {sum(row[-1] for row in gan_rows)}/{len(gan_rows)}")
