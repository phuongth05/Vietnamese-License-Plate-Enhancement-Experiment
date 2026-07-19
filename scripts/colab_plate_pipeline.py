# Colab-ready license plate enhancement/OCR pipeline.
#
# Recommended Colab setup cells:
#   %env FLAGS_use_onednn=0
#   !pip -q install opencv-python-headless matplotlib numpy pandas paddleocr paddlepaddle
#
# Then upload this script and run:
#   !python colab_plate_pipeline.py
#
# Or paste the script into a Colab cell and run it directly.

from pathlib import Path
import json
import math
import os

# These must be set before Paddle/PaddleOCR is imported. Some Colab images hit
# a PaddlePaddle v3 + oneDNN/PIR inference bug unless both legacy and new flags
# are disabled.
os.environ["FLAGS_use_onednn"] = "0"
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUT_DIR = Path("plate_outputs_colab")
OUT_DIR.mkdir(exist_ok=True)

RUN_PADDLEOCR = True

# Default crop tuned for the image you sent.
# If you upload a higher-resolution original, update these coordinates.
DEFAULT_CROP = {
    "broad": (235, 235, 305, 330),  # x1, y1, x2, y2
    "tight": (250, 250, 295, 320),
    "perspective_src": [[6, 7], [34, 3], [42, 60], [14, 68]],
}


def maybe_upload_image():
    """Upload one image in Colab, otherwise ask for a local path."""
    try:
        from google.colab import files

        uploaded = files.upload()
        if not uploaded:
            raise SystemExit("No image uploaded.")
        return Path(next(iter(uploaded.keys())))
    except Exception:
        path = input("Image path: ").strip().strip('"')
        return Path(path)


def imread(path):
    img = cv2.imread(str(path))
    if img is None:
        raise SystemExit(f"Cannot read image: {path}")
    return img


def save(name, img):
    path = OUT_DIR / name
    cv2.imwrite(str(path), img)
    return path


def bgr_to_rgb(img):
    if len(img.shape) == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def show(img, title=None, figsize=(8, 5)):
    plt.figure(figsize=figsize)
    plt.imshow(bgr_to_rgb(img), cmap="gray" if len(img.shape) == 2 else None)
    if title:
        plt.title(title)
    plt.axis("off")
    plt.show()


def unsharp(img, amount=1.5, radius=1.2):
    blur = cv2.GaussianBlur(img, (0, 0), radius)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


def clahe_luma(img, clip=2.5, grid=(8, 8)):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def make_grid_reference(img):
    out = img.copy()
    h, w = out.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    step = max(25, int(round(min(w, h) / 10 / 25)) * 25)
    for x in range(0, w, step):
        cv2.line(out, (x, 0), (x, h), (0, 0, 255), 1)
        cv2.putText(out, str(x), (x + 2, 15), font, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
    for y in range(0, h, step):
        cv2.line(out, (0, y), (w, y), (255, 0, 0), 1)
        cv2.putText(out, str(y), (2, y + 15), font, 0.45, (255, 0, 0), 1, cv2.LINE_AA)
    return save("00_original_grid.png", out)


def crop_rect(img, rect):
    x1, y1, x2, y2 = rect
    return img[y1:y2, x1:x2]


def generate_variants(img, crop_cfg):
    outputs = {}

    broad = crop_rect(img, crop_cfg["broad"])
    tight = crop_rect(img, crop_cfg["tight"])
    outputs["01_broad_crop"] = broad
    outputs["02_tight_crop"] = tight

    center = (tight.shape[1] / 2, tight.shape[0] / 2)
    rot = cv2.getRotationMatrix2D(center, 18, 1.0)
    rotated = cv2.warpAffine(
        tight,
        rot,
        (tight.shape[1], tight.shape[0]),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    outputs["03_rotated"] = rotated

    src = np.float32(crop_cfg["perspective_src"])
    dst = np.float32([[0, 0], [220, 0], [220, 110], [0, 110]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    plate = cv2.warpPerspective(tight, matrix, (220, 110), flags=cv2.INTER_CUBIC)
    outputs["04_perspective_crop"] = plate

    for scale in (2, 4, 8):
        up = cv2.resize(plate, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        outputs[f"05_upscaled_x{scale}"] = up
        den = cv2.fastNlMeansDenoisingColored(up, None, 5, 5, 7, 21)
        outputs[f"06_denoised_x{scale}"] = den
        enh = clahe_luma(den, clip=2.5)
        outputs[f"07_clahe_x{scale}"] = enh
        sharp = unsharp(enh, amount=1.4, radius=1.0)
        outputs[f"08_sharpened_x{scale}"] = sharp

        gray = cv2.cvtColor(sharp, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        outputs[f"09_gray_equalized_x{scale}"] = gray
        outputs[f"10_otsu_x{scale}"] = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )[1]
        outputs[f"11_adaptive_x{scale}"] = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 3
        )

    paths = {}
    for name, variant in outputs.items():
        paths[name] = save(f"{name}.png", variant)
    return paths


def make_contact_sheet(paths):
    files = [Path(p) for p in paths.values()]
    thumbs = []
    font = cv2.FONT_HERSHEY_SIMPLEX
    maxw, maxh = 420, 250
    for f in files:
        img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        scale = min(maxw / w, (maxh - 28) / h)
        resized = cv2.resize(
            img,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        canvas = np.full((maxh, maxw, 3), 255, np.uint8)
        canvas[24 : 24 + resized.shape[0], 0 : resized.shape[1]] = resized
        cv2.putText(canvas, f.stem, (4, 17), font, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        thumbs.append(canvas)

    cols = 2
    rows = []
    for i in range(0, len(thumbs), cols):
        row = thumbs[i : i + cols]
        while len(row) < cols:
            row.append(np.full_like(thumbs[0], 255))
        rows.append(np.hstack(row))
    sheet = np.vstack(rows)
    path = save("contact_sheet.png", sheet)
    return path


def try_paddleocr(image_paths):
    # PaddleOCR v3 can hit oneDNN/PIR runtime issues on some Colab images.
    # This flag must be set before Paddle/PaddleOCR is imported.
    os.environ["FLAGS_use_onednn"] = "0"
    os.environ["FLAGS_use_mkldnn"] = "0"
    os.environ["FLAGS_enable_pir_api"] = "0"

    try:
        from paddleocr import PaddleOCR
    except Exception as exc:
        return [{"engine": "paddleocr", "file": "", "text": "", "confidence": 0, "error": str(exc)}]

    try:
        ocr = PaddleOCR(use_textline_orientation=True, lang="en")
    except TypeError:
        ocr = PaddleOCR(use_angle_cls=True, lang="en")
    except Exception as exc:
        return [{"engine": "paddleocr", "file": "", "text": "", "confidence": 0, "error": str(exc)}]

    rows = []
    for name, path in image_paths.items():
        try:
            try:
                result = ocr.ocr(str(path), cls=True)
            except TypeError:
                result = ocr.predict(str(path))
        except Exception as exc:
            rows.append({
                "engine": "paddleocr",
                "file": name,
                "text": "",
                "confidence": 0,
                "error": str(exc),
            })
            continue

        texts = []
        confs = []
        if isinstance(result, list):
            for page in result:
                if isinstance(page, dict):
                    rec_texts = page.get("rec_texts") or []
                    rec_scores = page.get("rec_scores") or []
                    texts.extend([str(t) for t in rec_texts])
                    confs.extend([float(s) for s in rec_scores])
                elif page:
                    for line in page:
                        try:
                            texts.append(str(line[1][0]))
                            confs.append(float(line[1][1]))
                        except Exception:
                            pass

        rows.append({
            "engine": "paddleocr",
            "file": name,
            "text": " ".join(texts),
            "confidence": round(float(np.mean(confs)), 4) if confs else 0,
            "error": "",
        })
    return rows


def main():
    image_path = maybe_upload_image()
    img = imread(image_path)

    grid_path = make_grid_reference(img)
    print(f"Grid reference saved: {grid_path}")
    show(cv2.imread(str(grid_path)), "Grid reference")

    crop_cfg = DEFAULT_CROP.copy()
    with open(OUT_DIR / "crop_config.json", "w", encoding="utf-8") as f:
        json.dump(crop_cfg, f, indent=2)

    variant_paths = generate_variants(img, crop_cfg)
    sheet_path = make_contact_sheet(variant_paths)
    print(f"Contact sheet saved: {sheet_path}")
    show(cv2.imread(str(sheet_path)), "Enhancement variants", figsize=(12, 16))

    rows = []
    # OCR only on stronger variants to reduce noise.
    selected = {
        k: v
        for k, v in variant_paths.items()
        if k.startswith(("07_clahe", "08_sharpened", "09_gray", "10_otsu", "11_adaptive"))
    }
    if RUN_PADDLEOCR:
        rows.extend(try_paddleocr(selected))

    df = pd.DataFrame(rows)
    if "confidence" in df.columns:
        df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce").fillna(0)
    result_path = OUT_DIR / "ocr_results.csv"
    df.to_csv(result_path, index=False)
    print(f"OCR results saved: {result_path}")
    sorted_df = df.sort_values(["engine", "confidence"], ascending=[True, False])
    try:
        from IPython.display import display

        display(sorted_df)
    except Exception:
        print(sorted_df.to_string(index=False))

    print("\nImportant: treat OCR output as hints only. For this image, the plate is very low-resolution.")


if __name__ == "__main__":
    main()
