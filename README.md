# Vietnamese License Plate Enhancement Experiment

This is a small computer vision side project exploring how far open-source ANPR tools can go on a difficult Vietnamese license plate image.

The input case is not a clean benchmark image. The plate is small, angled, partially blurred, and captured from a surveillance-like viewpoint. Most open-source license plate detectors and OCR pipelines I tried appear to work best in ideal conditions: large plates, frontal perspective, good contrast, and relatively clean crops. On this case, those assumptions broke down.

## Result

The final plate reading was not produced by a single model with high confidence. It came from generating multiple enhanced plate crops and then comparing character shapes across softened, sharpened, thresholded, and contrast-enhanced versions.

Most likely reading:

```text
69-M1
520.70
```

Uncertain characters:

- `M` is likely, but not 100% certain.
- The `0` after `52` is likely, but not 100% certain.
- The final `0` after `7` is likely, but not 100% certain.

So the working conclusion is:

```text
69-M1 520.70
```

with the uncertain positions explicitly marked in the notes above.

## What I Tried

The project went through three main directions.

First, I tried direct open-source detection and OCR pipelines. YOLO-based license plate detectors were able to work on best-case examples, but they did not reliably detect this specific plate. The main issue is that the plate is tiny, angled, and visually degraded. I could not find an open-source model that handled this Vietnamese angled plate robustly out of the box.

Second, I built preprocessing notebooks to produce many enhanced versions of the plate crop. These include upscaling, grayscale conversion, CLAHE, histogram equalization, gamma correction, denoising, sharpening, thresholding, morphology, and edge enhancement. The goal was to improve the plate enough for OCR or manual character comparison.

Third, I tested OCR-oriented ranking with PaddleOCR. In practice, PaddleOCR was useful as an experiment, but the main successful reading came from comparing visual patterns manually across enhanced outputs. For example, when a character could not reasonably match one digit/letter shape after both softening and sharpening, that option was eliminated.

## Repository Structure

```text
.
|-- notebooks/
|   |-- 00_colab_run_log.ipynb
|   |-- 01_plate_enhancement_experiments.ipynb
|   |-- 02_paddleocr_cuda_experiment.ipynb
|   `-- 03_auto_best_paddleocr_pipeline.ipynb
|-- scripts/
|   `-- colab_plate_pipeline.py
|-- data/
|   `-- .gitkeep
|-- models/
|   `-- .gitkeep
|-- reports/
|-- requirements.txt
|-- LICENSE
`-- README.md
```

Local images, generated outputs, zip files, and model weights are intentionally ignored by Git because they may be large, private, or have separate licenses.

## Notebooks

`notebooks/01_plate_enhancement_experiments.ipynb`

Generates many image enhancement variants without performing OCR. This is the most useful notebook for inspecting which preprocessing method makes the plate most readable.

`notebooks/02_paddleocr_cuda_experiment.ipynb`

Tests PaddleOCR with CUDA on Colab. This notebook was used to investigate whether GPU OCR improved the result.

`notebooks/03_auto_best_paddleocr_pipeline.ipynb`

Attempts an automatic YOLO + preprocessing + PaddleOCR ranking pipeline. The design is useful, but the detector still depends heavily on whether the YOLO model can find the plate in the first place.

`notebooks/00_colab_run_log.ipynb`

Small Colab run log from earlier experiments.

## Main Lessons

Open-source ANPR models are not magic plate readers. Many of them are trained or demonstrated on clean, frontal, high-resolution plates. When the plate is small, skewed, blurred, and country-specific, detection and OCR can fail before preprocessing even has a chance to help.

For this image, the most reliable path was:

1. Locate and crop the plate area.
2. Generate multiple enhancement variants.
3. Compare character shapes across variants.
4. Use Vietnamese plate format constraints.
5. Eliminate impossible characters rather than trusting a single OCR prediction.

This makes the final result a reasoned estimate, not a fully automatic high-confidence ANPR output.

## Running In Colab

Upload the target image and, if available, a YOLO license plate detector weight file.

Expected paths used by the ANPR notebook:

```python
IMAGE_PATH = "/content/car.jpg"
YOLO_MODEL = "/content/license_plate.pt"
```

For enhancement-only work, use:

```text
notebooks/01_plate_enhancement_experiments.ipynb
```

For PaddleOCR GPU experiments, use:

```text
notebooks/02_paddleocr_cuda_experiment.ipynb
```

## Dependencies

The notebooks install what they need inside Colab. For local reference:

```bash
pip install -r requirements.txt
```

PaddleOCR GPU installation is handled separately inside the relevant notebook because PaddlePaddle wheels depend on CUDA versions.

## Limitations

- The detector may fail when the plate is too small, skewed, or blurred.
- OCR confidence is not reliable when the crop contains too few real pixels.
- Aggressive sharpening or super-resolution can invent details, so enhanced images must be treated as clues, not proof.
- The final reading in this project includes uncertain characters and should not be treated as legally conclusive evidence.

## License

MIT License.
