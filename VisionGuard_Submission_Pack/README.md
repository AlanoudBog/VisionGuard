# VisionGuard — Steel Surface Defect Detection

VisionGuard is a computer-vision prototype for detecting and localizing visible surface defects on **steel surfaces**. It uses an object-detection model to identify six defect categories and draw bounding boxes around detected defects.

The project demonstrates a practical quality-inspection workflow using a public dataset and transfer learning. It is an academic prototype, not a certified industrial inspection or safety system.

## 1. Project overview and problem description

Manual visual inspection of steel surfaces can be time-consuming and may vary between inspectors. VisionGuard explores how computer vision can assist this process by analyzing an image of a steel surface and identifying visible defects.

**Purpose:** detect the presence, category, and location of visible surface defects.

**Expected system output:** an image or video frame annotated with predicted bounding boxes, defect labels, and confidence scores. The system does not measure mechanical properties, determine the structural integrity of steel, or certify a product as safe.

## 2. Defect categories

The project uses the six categories provided by the NEU-DET dataset:

| ID | Class | Description |
|---:|---|---|
| 0 | `crazing` | Fine crack-like surface patterns |
| 1 | `inclusion` | Inclusion defects |
| 2 | `patches` | Patch-like surface defects |
| 3 | `pitted_surface` | Pits or small cavities |
| 4 | `rolled-in_scale` | Rolled-in oxide scale |
| 5 | `scratches` | Surface scratches |

## 3. Dataset and preparation

- **Dataset:** NEU-DET (NEU surface defect database).
- **Dataset content:** 1,800 grayscale images across six defect categories, with Pascal VOC XML annotations.
- **Project split used for training:** 1,439 images.
- **Validation split used for evaluation:** 361 images.
- **Independent test split:** not available in the supplied dataset/run. Therefore, all aggregate metrics below are validation results, not independent test results.
- **Annotation conversion:** Pascal VOC XML bounding boxes were converted into YOLO text-label format.
- **Checks recorded in the notebook:** 1,800 XML/image pairs processed, zero missing image matches, and zero invalid boxes reported during conversion.

The source archive showed a one-file discrepancy between the raw image and XML counts in the train and validation folders (one additional training image and one additional validation XML). The conversion output nevertheless reported 1,800 successfully paired annotations/images. The split and pairing should be checked if the dataset is regenerated; do not describe the source folders as perfectly balanced without this qualification.

Dataset information: https://faculty.neu.edu.cn/songkc/en/zdylm/263265/

## 4. Model and implementation workflow

- **Computer vision task:** object detection.
- **Model:** Ultralytics YOLO11n.
- **Initialization:** pretrained `yolo11n.pt` weights, followed by fine-tuning on NEU-DET.
- **Training configuration:** 100 epochs, image size 640 × 640, batch size 16.
- **Training hardware:** Google Colab Tesla T4 GPU.
- **Recorded software:** Ultralytics 8.4.264, Python 3.13.18, PyTorch 2.14.1+cu130.

**Workflow:**

1. Load the NEU-DET image and XML annotation archive.
2. Convert Pascal VOC annotations to YOLO format.
3. Check image/annotation pairing, class labels, and bounding boxes.
4. Fine-tune YOLO11n using the training split.
5. Evaluate the trained model on the validation split.
6. Analyze confidence thresholds and illustrative false-positive/false-negative costs.
7. Run inference on images and video.
8. Export the trained PyTorch checkpoint to ONNX.

The executed notebook, including its saved outputs, is provided as `VisionGuard_NEU_DET_End_to_End.ipynb`.

## 5. Results and evaluation

The following results were reported by Ultralytics on the 361-image validation split (857 annotated instances):

| Metric | Validation result |
|---|---:|
| Precision | 0.6833 |
| Recall | 0.6936 |
| mAP@0.50 | 0.7428 |
| mAP@0.50:0.95 | 0.4003 |

### Per-class AP@0.50

| Defect class | AP@0.50 |
|---|---:|
| `crazing` | 0.5609 |
| `inclusion` | 0.8136 |
| `patches` | 0.9274 |
| `pitted_surface` | 0.8139 |
| `rolled-in_scale` | 0.5329 |
| `scratches` | 0.8081 |

The strongest AP@0.50 was obtained for `patches` (0.9274). `rolled-in_scale` (0.5329) and `crazing` (0.5609) were the most challenging categories in this validation run.

### Confidence-threshold and risk-cost analysis

A separate custom analysis compared confidence thresholds using prediction-to-ground-truth matching at IoU ≥ 0.50:

- Best F1 threshold: **0.35**, with F1 = **0.6819**.
- Lowest estimated-cost threshold: **0.15**, with estimated loss = **29,215**.
- Assumed false-negative cost: **100 units**.
- Assumed false-positive cost: **15 units**.

These costs are illustrative assumptions, not real factory measurements or currency. The lower cost-optimal threshold favors detecting more defects because a missed defect is assigned a higher penalty than a false alarm. This custom threshold analysis was performed on the validation split and is not the same as Ultralytics' mAP calculation. Since the same validation split was used for model evaluation and threshold selection, the estimated loss should not be treated as an unbiased result on unseen test data.

### Successful prediction and failure case

Two real validation examples were selected by running the exported ONNX model using OpenCV DNN and comparing its predictions with the paired Pascal VOC XML ground-truth annotations. The matching criterion was correct class and IoU ≥ 0.50.

**Successful example — `pitted_surface_249.jpg`**

- Ground-truth class: `pitted_surface`.
- Predicted class: `pitted_surface`.
- Confidence: **0.8473**.
- IoU with ground truth: **0.9588**.
- Outcome: correct classification and accurate localization.

Image: [`assets/success_case.png`](assets/success_case.png)

**Failure example — `rolled-in_scale_261.jpg`**

- Ground-truth class: `rolled-in_scale`.
- The model produced six boxes of the same class at confidence threshold 0.15.
- Highest IoU between a prediction and the ground-truth box: **0.3425**.
- Outcome: localization failure under the IoU ≥ 0.50 criterion; the predicted boxes were fragmented or misaligned.

Image: [`assets/failure_case.png`](assets/failure_case.png)

The examples are illustrative cases and should be considered alongside the aggregate validation metrics. More details are available in `results/PREDICTION_CASES.md`.

### Model size and runtime

| Item | Recorded result |
|---|---:|
| PyTorch checkpoint size | 5.26 MB |
| Mean prediction latency | 11.37 ms/image |
| Median prediction latency | 10.53 ms/image |
| Approximate throughput | 87.95 FPS |
| Exported ONNX size | 10.09 MB |

The latency and FPS figures were measured through the Ultralytics prediction pipeline in the reported Colab session. They depend on the hardware and inference settings and should not be treated as guaranteed production performance. The notebook also recorded a separate video inference run of 165 frames at approximately 66.42 FPS; that result used a different pipeline measurement and should not be directly compared with the image benchmark above.

## 6. Deployment and optimization

The trained PyTorch model was successfully exported to ONNX:

- PyTorch weights: `models/best.pt`
- ONNX model: `models/best.onnx`
- ONNX file size: approximately 10.09 MB.

The ONNX model was also used for the two example predictions documented above, through OpenCV DNN. An ONNX Runtime benchmark and a systematic accuracy/latency comparison between ONNX and PyTorch were not performed. Therefore, this project reports successful ONNX export and an ONNX inference demonstration, but does not claim that ONNX improved runtime performance.

A simple PyTorch inference script is provided at `src/predict.py`.

## 7. How to run the project

### 7.1 Environment setup

Python 3.10 or later is recommended. Create and activate a virtual environment, then install the listed dependencies:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 7.2 Run inference with the trained PyTorch model

Run on one image:

```bash
python src/predict.py --weights models/best.pt --source path/to/image.jpg --conf 0.15
```

Run on a directory:

```bash
python src/predict.py --weights models/best.pt --source path/to/images --conf 0.15
```

Run on a video:

```bash
python src/predict.py --weights models/best.pt --source path/to/video.mp4 --conf 0.15
```

Optional arguments include `--imgsz 640`, `--device 0` (GPU) or `--device cpu`, and output options `--project` and `--name`. Prediction results are saved by Ultralytics under the selected output directory.

### 7.3 Reproduce training and evaluation

Open `VisionGuard_NEU_DET_End_to_End.ipynb` in Google Colab or Jupyter. Obtain the NEU-DET dataset from its source and follow the notebook cells in order. The dataset archive is not included in this repository package.

## 8. Technologies used

- Python
- PyTorch
- Ultralytics YOLO11n
- OpenCV
- ONNX
- Google Colab
- Pascal VOC XML and YOLO annotation formats

## 9. Limitations and future improvements

1. Create a separate, representative test split and report final metrics on data not used for threshold selection.
2. Verify the original train/validation image-to-XML pairing discrepancy when regenerating the dataset.
3. Inspect and correct duplicate or inconsistent annotations before training.
4. Collect additional images from real production environments to evaluate generalization beyond the public dataset.
5. Improve detection of `crazing` and `rolled-in_scale` through targeted data inspection, augmentation, and model experiments.
6. Tune confidence thresholds using validated operational costs and factory requirements.
7. Benchmark ONNX Runtime on the intended deployment hardware and compare its accuracy and latency with PyTorch.
8. Evaluate quantization only after measuring its impact on accuracy and speed.

## 10. Repository structure

```text
VisionGuard/
├── VisionGuard_NEU_DET_End_to_End.ipynb
├── README.md
├── requirements.txt
├── data.yaml.example
├── .gitignore
├── models/
│   ├── best.pt
│   └── best.onnx
├── assets/
│   ├── success_case.png
│   ├── failure_case.png
│   └── threshold_analysis.webp
├── results/
│   ├── results.json
│   └── PREDICTION_CASES.md
│   
└── src/
    └── predict.py
```

The NEU-DET source archive is not included. Check its usage and redistribution terms before publishing any dataset files.

## 11. References

1. NEU Surface Defect Database, Northeastern University: https://faculty.neu.edu.cn/songkc/en/zdylm/263265/
2. Ultralytics YOLO11 documentation: https://docs.ultralytics.com/models/yolo11
3. Ultralytics training documentation: https://docs.ultralytics.com/modes/train
4. Ultralytics export documentation: https://docs.ultralytics.com/modes/export
5. SDAIA Academy GitHub: https://github.com/SDAIAAcademy

Course submission form: https://forms.gle/xWNuFdZ9woXoFeDR7
