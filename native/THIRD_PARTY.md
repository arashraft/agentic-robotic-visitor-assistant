# Model and interface references

Legacy models are downloaded separately and verified by SHA256 in `tools/download_models.py`. Model licenses are included under `licenses/`.

- [OpenCV Zoo YoutuReID](https://github.com/opencv/opencv_zoo/tree/main/models/person_reid_youtureid): `person_reid_youtu_2021nov.onnx`; RGB input 128×256, ImageNet channel normalization, normalized 768-dimensional output. Apache-2.0.
- [OpenCV Zoo SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface): `face_recognition_sface_2021dec.onnx`; five-landmark alignment through OpenCV FaceRecognizerSF, normalized 128-dimensional output. Apache-2.0.
- [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet): pinned 2023 model for OpenCV 4.11. License distributed with this model is in `licenses/face_detection_yunet_LICENSE.txt`.
- [Installed ZED wrapper object publisher](https://github.com/stereolabs/zed-ros2-wrapper/blob/33dfefa07087281d309f9ddf471ab804a3e8474c/zed_components/src/zed_camera/src/zed_camera_component_objdet.cpp): native SDK 2D boxes are copied without rescaling; this release checks live publish-resolution parameters and scales boxes accordingly.
- [Installed ZED wrapper image publisher](https://github.com/stereolabs/zed-ros2-wrapper/blob/33dfefa07087281d309f9ddf471ab804a3e8474c/zed_components/src/zed_camera/src/zed_camera_component_video_depth.cpp): RGB rectified image uses the left optical frame. Raw image subscription is sufficient for color; no extra JPEG stream is requested by the embedding worker.
- [Librealsense projection documentation](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0): optical coordinates and aligned depth. RealSense is not used for robot localization in this release.

The ZIP now contains a derived OSNet ONNX graph; face weights are downloaded separately. Similarity thresholds in the demo are configurable policy values, not calibrated identity confidence scores.


## GPU profile added in PEOPLE_RUNTIME_GPU_V1

- OSNet x1.0, MSMT17 combineall: [author model repository](https://huggingface.co/kaiyangzhou/osnet), revision `a5c5cc037c24235cda3b21085b93ad77c9616224`; architecture [deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid), revision `f8cd150fdf77e8d9e1ed143b7f308c2c609ded50`. Bundled ONNX is an evaluation-mode export with the classifier unused; 1x3x256x128 RGB, ImageNet normalization, 512-dimensional feature. Source code MIT license is included. Exact source/weight/export hashes are in `assets/osnet_provenance.json`.
- [InsightFace buffalo_l](https://github.com/deepinsight/insightface/releases/tag/v0.7): SCRFD-10G `det_10g.onnx`, ArcFace R50 `w600k_r50.onnx`. Official archive and per-file SHA256 values are pinned in `tools/setup_people_gpu.py`. The pretrained weights are **non-commercial research only**, separate from the code license. See [upstream licensing](https://github.com/deepinsight/insightface#license) before commercial deployment.
- SCRFD decoding follows the upstream three-level (strides 8/16/32, two anchors each) distance/landmark output contract, top-left letterboxing, RGB `(pixel-127.5)/128` normalization and 0.4 IoU NMS. Detection runs at 640x640 with threshold 0.5.
- ArcFace uses the upstream five-landmark 112-pixel template and an orientation-preserving least-squares similarity transform, RGB `(pixel-127.5)/127.5` input. The checked R50 graph does not contain input mean/scale operators. No SFace alignment/normalization is reused for this different model.
- [TensorRT Python execution](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/python-api-docs.html): installed 10.x named-tensor API, fixed shapes and `execute_async_v3`. This project does not redistribute CUDA/TensorRT runtimes or compiled engines; engines are built on the Jetson.
