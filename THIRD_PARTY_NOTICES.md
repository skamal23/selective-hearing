# Third-Party Notices

Selective Hearing uses or adapts the following open-source projects and model
weights. Their original copyright notices and license terms continue to apply.

## LR-ASD

- Project: Long-term Recurrent Convolutional Network for Active Speaker Detection
- Source: https://github.com/Junhua-Liao/LR-ASD
- Source revision: `1b6dcd2d8fc2895683de6508ec6294ec47d388ca`
- License: MIT
- Used material: inference architecture and `pretrain_AVA.model` checkpoint

Copyright (c) 2025 Liao Junhua. The complete required MIT notice is included at
`LICENSES/LR-ASD-MIT.txt`.

## OpenCV Zoo Face Models

- Projects: YuNet face detector and SFace face recognizer
- Model sources: https://huggingface.co/opencv/face_detection_yunet and
  https://huggingface.co/opencv/face_recognition_sface
- Licenses: YuNet is MIT; SFace is Apache License 2.0
- Used material: ONNX model weights

YuNet copyright (c) 2020 Shiqi Yu; its complete MIT notice is included at
`LICENSES/YuNet-MIT.txt`. SFace's complete Apache-2.0 license is included at
`LICENSES/Apache-2.0.txt`.

## Jost

- Project: Jost typeface
- Source: https://github.com/indestructible-type/Jost
- License: SIL Open Font License 1.1
- Used material: variable TrueType font bundled with the desktop interface

The complete font license is included at
`desktop/src/assets/fonts/Jost-OFL.txt`.

## FluidAudio, Community-1 Diarization, and Parakeet ASR

Selective Hearing uses FluidAudio revision
`5fc19fcde8aff5970ab18c974b109891479384c2`, Copyright FluidInference
contributors, under the Apache License 2.0. FluidAudio's offline diarization
model stack includes the pyannote Community-1 segmentation model. Its model card
and attribution are available at
https://huggingface.co/pyannote/speaker-diarization-community-1.

Local transcription uses the Core ML conversion of NVIDIA Parakeet TDT 0.6B v3
distributed at
https://huggingface.co/FluidInference/parakeet-tdt-0.6b-v3-coreml. The model
card identifies the model as CC-BY-4.0 and links to its source model and
conversion details. Model weights are downloaded to the user's local FluidAudio
cache on first use and are not redistributed inside this repository.
