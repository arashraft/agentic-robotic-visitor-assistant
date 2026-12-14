# Requirements

The full robot stack runs on the Jetson/Go1 hardware described below. A separate development environment supports source inspection, knowledge-base checks and automated tests on a Linux host.

## Hardware and platform

| Requirement | Use |
| --- | --- |
| Unitree Go1 EDU with supported SDK connection | Native locomotion and telemetry |
| Jetson AGX Orin with mounted `/mnt/nvme` storage | ROS, local models, source and runtime data |
| ZED X and its working SDK/ROS driver | Front camera, people observations and localization |
| USB microphone/speaker, configured here for EMEET M0 Plus | Visitor and supervisor speech |
| Optional RealSense D435i with measured extrinsics | Alternate face source; ZED is the default |
| Windows with PowerShell and OpenSSH client | Remote console and moving-session heartbeat |
| Working operator↔Jetson and Jetson↔robot network links | SSH launch and runtime control |

The dependency record specifies Ubuntu 22.04, Python 3.10, ROS 2 Humble, JetPack `6.2.1+b38`, L4T `36.4.7`, CUDA toolkit `12.6.11-1` and TensorRT packages `10.3.0.30-1+cuda12.5`. These are the recorded target dependencies, not a compatibility claim for other combinations. This repository does not establish a measured minimum RAM/storage specification.

## System dependencies

Install the platform, camera driver and vendor ROS overlay before the Python environments. [Installation](installation.md) lists the vendor repository pins and expected paths.

```bash
bash native/tools/install_dependencies.sh
```

This helper installs build-essential/CMake/Eigen, colcon, system Python numerical/OpenCV/YAML packages, and Humble Nav2, bringup, MPPI controller, velocity smoother and xacro. It assumes the Ubuntu/ROS package sources already exist. Also provide `python3-venv`, `pulseaudio-utils`, `libsndfile1`, an active robot-user PulseAudio session and a local Ollama installation.

## Python environments

| Environment | Dependency file | Responsibilities |
| --- | --- | --- |
| Dialogue | [requirements/dialogue.txt](../requirements/dialogue.txt) | LangGraph, local-model HTTP calls, YAML |
| Audio and text inference | [requirements/audio.txt](../requirements/audio.txt) | ASR, TTS, ONNX text/gesture inference, audio and image I/O |
| People | [requirements/people.txt](../requirements/people.txt) | Image helpers, reference ONNX inference and TensorRT identity worker |
| Development and tests | [requirements/review.txt](../requirements/review.txt) | Offline application, enrollment and repository tests |

The installer creates separate environments; it does not install everything into the system Python. The audio/people environments inherit system packages to reach the target GPU/ROS libraries.

Two local Python 3.10/aarch64 GPU wheels must be supplied for fresh setup: **ONNX Runtime GPU 1.24.0** and **CTranslate2 4.8.2**, compatible with the target CUDA/cuDNN ABI. Setup also installs faster-whisper `1.2.1` and piper-tts `1.8.0` without resolving their transitive dependencies again. Filename checks do not prove a wheel is ABI-compatible; verify actual CUDA inference on the Jetson.

The people environment pins CPU ONNX Runtime for reference/preparation work. Runtime person embeddings use the separately built TensorRT backend. Do not infer that every environment must report an ONNX CUDA provider.

## Model assets

| Function | Configured model/backend |
| --- | --- |
| Dialogue | Local Ollama `qwen3:4b-instruct-2507-q4_K_M` |
| ASR | faster-whisper `medium.en` on CUDA |
| Speech synthesis | Piper Amy low voice |
| Retrieval | MiniLM bi-encoder plus MiniLM cross-encoder, ONNX CUDA |
| Body identity | OSNet appearance embeddings, TensorRT |
| Face identity | SCRFD detection and ArcFace embeddings, TensorRT |
| Palm/hand gestures | OpenCV Zoo MediaPipe ONNX models |

[Model assets](models.md) documents revisions, hashes and preparation. Most weights and all newly built TensorRT engines are obtained/generated during setup. Runtime expects local prepared assets; launching is not the model-download step.

## What is deployment-specific

The launchers expect the `/mnt/nvme` paths in `scripts/common.py`. The roster and command choices use the configured IDs `arash` and `fallah`. The KB is lab-specific. Navigation uses a configured flat-room envelope. [Configuration](configuration.md) identifies which files to adapt and which changes require coordinated code or native-build updates.
