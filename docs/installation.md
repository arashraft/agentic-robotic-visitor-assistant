# Installation

Read [requirements](requirements.md) first. Commands below run on the Jetson unless marked otherwise. Keep the repository checkout available: its `scripts/` folder manages the three deployed components.

## Inspect the source

From the repository root, check the source files:

```bash
python3 scripts/verify_source.py
```

After installation, `python3 scripts/doctor.py` checks deployed source, dependencies, assets and the native build gate. The installer refuses occupied destinations; use a separate checkout for source review and do not copy individual files into a running installation.

The Windows entry point is `app/robot_console.ps1`. It accepts `-RobotUser` and `-JetsonIP`. Follow [operations](usage.md) for stationary conversation and supervisor enrollment before a moving test.

## Fresh Jetson: platform prerequisites

The project targets the existing Ubuntu 22.04 / Python 3.10 / ROS 2 Humble layout. The dependency record specifies JetPack `6.2.1+b38`, L4T `36.4.7`, CUDA toolkit `12.6.11-1` and TensorRT packages `10.3.0.30-1+cuda12.5`. Verify the GPU/runtime ABI when selecting installation packages.

Prepare the mounted `/mnt/nvme` filesystem, JetPack GPU libraries, ROS Humble, the ZED SDK/camera driver, and the vendor ROS overlay first. This installer does not reflash the machine or replace the OS/GPU stack.

| Dependency | Location / dependency pin |
| --- | --- |
| Vendor ROS workspace | `/mnt/nvme/ros_ws/go1_ws`, installed `setup.bash` |
| SDK parent repository | `snt-arg/unitree_ros` at `8464976e0240e6b2d99b0a5c9795ce8d0f2a78dc` |
| Required SDK library | `src/unitree_ros/utils/unitree_legged_sdk/lib/cpp/arm64/libunitree_legged_sdk.a` |
| ZED wrapper | `stereolabs/zed-ros2-wrapper` at `33dfefa07087281d309f9ddf471ab804a3e8474c` |
| ZED examples/description workspace | `stereolabs/zed-ros2-examples` at `01dd0fb0e1d72773cb0c00fb6b0c1b32c21d0e32` |

Use the upstream [Unitree ROS repository](https://github.com/snt-arg/unitree_ros), [ZED ROS wrapper](https://github.com/stereolabs/zed-ros2-wrapper) and [ZED SDK documentation](https://www.stereolabs.com/docs/installation) for platform preparation. The driver is built from `native/src/go1_navigation/src/go1_driver.cpp`. Top-level pins do not prove the SDK submodule or binaries are byte-identical; verify the SDK build on the target.

The existing native dependency installer adds build tools and Humble navigation packages:

```bash
bash native/tools/install_dependencies.sh
```

Also ensure `python3-venv`, `pulseaudio-utils`, `libsndfile1`, the active user's PulseAudio session and Ollama are present. Obtain a Python 3.10/aarch64 **CUDA-enabled** ONNX Runtime 1.24.0 wheel and CTranslate2 4.8.2 wheel compatible with the Jetson's CUDA/cuDNN ABI. Supply local wheel paths compatible with the Jetson GPU stack. It will not substitute CPU inference for the working GPU setup.

## Stage source and environments

Run as the robot user. The user must own `/mnt/nvme/projects` and `/mnt/nvme/venvs`. Review the plan:

```bash
python3 scripts/setup.py
```

Then, on a fresh machine only:

```bash
python3 scripts/setup.py --apply \
  --ort-wheel /path/to/onnxruntime_gpu-1.24.0-cp310-cp310-linux_aarch64.whl \
  --ct2-wheel /path/to/ctranslate2-4.8.2-cp310-cp310-linux_aarch64.whl
```

Replace these example paths with your actual compatible wheel filenames. The installer creates three Python environments, installs their specified dependencies and stages source at the paths below. It refuses existing destinations. If interrupted, the same command with `--resume` accepts only directories marked as created by this source checkout and refuses to overwrite edited source.

| Repository component | Deployment path |
| --- | --- |
| `app` | `/mnt/nvme/projects/go1_langgraph/go1_fast_robot_r1` |
| `native` | `/mnt/nvme/projects/go1_ros_people_v1` |
| `shared_audio` | `/mnt/nvme/projects/go1_simple_demo` |
| Dialogue environment | `/mnt/nvme/projects/go1_langgraph/go1_dialogue_reference_r2/.venv` |
| Speech/retrieval environment | `/mnt/nvme/venvs/go1_access` |
| Recognition environment | `/mnt/nvme/venvs/go1_people` |

Workers import the shared modules directly from their configured source directory.

## Prepare models

Run from the repository as the same user who will run the robot:

```bash
/mnt/nvme/venvs/go1_access/bin/python scripts/models.py
/mnt/nvme/venvs/go1_access/bin/python scripts/models.py --apply
```

The first prints the plan. The second downloads the pinned text/gesture assets, prepares speech and the local dialogue model, and runs the TensorRT builder. You can select `--group text`, `speech`, `gestures`, `identity` or `llm` to retry one stage. Stop the driver and embedding worker before identity engine preparation; their existing locks enforce this.

MiniLM and gesture downloads enforce pinned hashes. The bundled OSNet graph is verified by its checksum. Face weights are downloaded by the builder and verified against pinned hashes; engines are built and numerically checked on the Jetson. Whisper and Piper upstream revisions are resolved and recorded when downloaded. The Ollama model tag is specified in `scripts/common.py`. See [models.md](models.md).

## Build and install the inactive service

```bash
cd /mnt/nvme/projects/go1_ros_people_v1
bash tools/build.sh
```

This performs the actual C++/ROS build, installed-runtime checks, CTest and native/offline suites before recording a new gate. It is required on a fresh deployment. It does not constitute a moving robot acceptance test.

Return to the repository directory, then install a service for the desired account:

```bash
sudo python3 scripts/install_service.py --user "$USER"
python3 scripts/doctor.py
```

The service adapter creates a unit using the service manager's template. It neither starts nor enables it, and preserves any existing different unit. Continue with [supervisor enrollment](usage.md#enroll-the-supervisor-first).

## Portability limits

The runtime expects the mounted `/mnt/nvme` layout. Moving deployment paths, replacing models, adding supervisor IDs or changing the navigation envelope requires coordinated configuration and integration tests. Prepare the OS, vendor SDKs and GPU stack before using the staged installer. Check GPU inference, camera/audio access and the native build on the target Jetson before operating the robot.
