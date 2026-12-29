# Prediction evidence — VisionGuard

The two examples below were selected by running the supplied `best.onnx` model through OpenCV DNN on the original validation images. Input images were resized to 640 × 640; confidence threshold = 0.15; class-wise NMS IoU threshold = 0.70. Ground-truth boxes were read from the paired Pascal VOC XML files. A prediction was counted as a match only when its class was correct and IoU ≥ 0.50.

## Successful case

- Image: `assets/success_case.png`
- Original image: `NEU-DET/validation/images/pitted_surface/pitted_surface_249.jpg`
- Ground-truth class: `pitted_surface`
- Predicted class: `pitted_surface`
- Confidence: 0.8473
- IoU with ground truth: 0.9588
- Result: successful localization and classification.

## Failure case

- Image: `assets/failure_case.png`
- Original image: `NEU-DET/validation/images/rolled-in_scale/rolled-in_scale_261.jpg`
- Ground-truth class: `rolled-in_scale`
- The model produced six boxes of the same class at the selected threshold.
- Highest IoU between any prediction and the ground-truth box: 0.3425.
- Result: failure to localize the defect at the IoU ≥ 0.50 matching criterion. The predictions are fragmented/misaligned and do not provide a sufficiently accurate defect box.

## Interpretation

The success case demonstrates that the model can localize a `pitted_surface` defect accurately. The failure case demonstrates a localization problem on `rolled-in_scale`, consistent with its comparatively low AP@0.50 in the validation results. These are illustrative examples, not a replacement for aggregate metrics.

## Reproduction caveat

The ONNX model was executed using OpenCV DNN in this analysis environment. This is an ONNX inference demonstration, not an ONNX Runtime benchmark. Runtime numbers from this analysis must not be compared directly with the Colab PyTorch timings.
