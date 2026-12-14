# Installation tooling

The setup tools turn the repository into a staged Jetson installation: check prerequisites, place source, create environments, prepare models, build native components and inspect readiness. Each step has its own inputs and evidence of completion.

Follow [requirements](../requirements.md) and [installation](../installation.md) to run the project. Read this module when adapting the tooling or model preparation. The default setup command prints a plan; applying it uses the documented deployment layout and refuses occupied destinations.

[Architecture](../architecture.md) · [All modules](../modules.md) · [Development](../development.md)

## Design

Installation is staged: platform prerequisites, source/environments, assets, native build, service registration, diagnostics. `setup.py` defaults to a printed plan. `--apply` requires the target layout and refuses occupied destinations. `--resume` only resumes directories owned by that exact staged installation and rejects edited source.

Model preparation runs before launch. The native build writes a gate record after its build and test stages complete. Source checksums identify the inputs used for staging and build checks.

## Installation stages and ownership

| Stage | Why it is separate | Result to inspect |
| --- | --- | --- |
| Platform prerequisites | ROS, CUDA, camera SDKs and architecture-specific GPU wheels belong to the target platform | [Requirements](../requirements.md), actual device/library imports |
| Source staging | Launchers expect three deployed component roots | Planned paths, ownership markers and exact source matches |
| Python environments | ROS, dialogue and inference packages have different dependency constraints | Correct interpreter for each worker |
| Model preparation | Downloads and engine building are not part of a visitor interaction | Asset provenance, hashes and target numerical checks |
| Native build | ROS/C++ binaries must correspond to these source inputs | Build and runtime gate records |
| Service registration | Registering the service does not grant a motion lease | Installed inactive unit and explicit operator launch |
| Diagnosis | A file existing does not establish a usable dependency/model | `doctor.py` results and component readiness |

`setup.py` is for a fresh staged installation, not an in-place overwrite of an existing robot deployment. Its resume markers tie an interrupted setup to the same source. `verify_source.py` checks recorded bytes; `doctor.py` checks installed dependencies/assets/build evidence. A new dependency should be added to the environment that actually imports it and to the corresponding diagnostic, rather than installed globally to make one shell command succeed.

The native source digest associates the build gate with its input files. After editing native code or configuration, rebuild on the Jetson to regenerate the gate for those inputs. The [installation page](../installation.md) gives the executable sequence, while [configuration](../configuration.md) maps the deployed paths and runtime data.

## Implementation

| File | Responsibility |
| --- | --- |
| [scripts/common.py](../../scripts/common.py) | Deployment paths, environment locations and shared helpers |
| [scripts/setup.py](../../scripts/setup.py) | Plan/apply/resume fresh deployment |
| [scripts/models.py](../../scripts/models.py) | Prepare local model assets by group |
| [scripts/install_service.py](../../scripts/install_service.py) | Install an inactive native service unit |
| [scripts/doctor.py](../../scripts/doctor.py) | Installed source/dependency/model/build checks |
| [scripts/verify_source.py](../../scripts/verify_source.py) | Compare packaged/deployed bytes |
| [scripts/update_checksums.py](../../scripts/update_checksums.py) | Record source fingerprints |
| [native/tools/build.sh](../../native/tools/build.sh) | Target build and native validation gates |

## Inputs, outputs and connections

| Boundary | Contract |
| --- | --- |
| Receives | Repository source, prerequisite platform and explicit compatible wheel paths |
| Creates | Three source destinations/environments and separately prepared assets |
| Verifies | Source integrity, dependency/model availability and target build state |

## Use this module

Follow [installation](../installation.md) in order. Use `scripts/models.py --group text`, `speech`, `gestures`, `identity` or `llm` to prepare a specific group with the audio environment. `doctor.py` checks deployed components; `verify_source.py` checks the checkout unless `--installed` is given.

## Modify or extend

For a new dependency, put it in the correct environment requirement or target prerequisite and extend the corresponding diagnostic check. For new assets, record provenance/hash and preparation/validation. Keep setup non-overwriting and distinguish network preparation from offline runtime. Coordinate deployment path changes with all launchers.

Choose the intended result below. Each linked guide gives the edit order, connected files and acceptance checks.

| Desired change | Follow this path | Step-by-step guide |
| --- | --- | --- |
| Add a dependency or move installation paths | Requirements/layout → launchers → diagnostics | [Deployment changes](../development.md#change-dependencies-or-deployment-paths) |
| Add or replace an identity asset | Metadata → builder/reference check → model signature | [Model preparation](../development.md#replace-an-identity-model) |

## Verify a change

From the repository root, after creating the [development environment](../development.md):

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_packaging_tools.py'
python3 scripts/verify_source.py
```

## Diagnose a failure

The installer is not an in-place upgrader or OS image. A wheel filename matching Python/aarch64 does not prove its CUDA ABI works. Fresh GPU installs, model downloads and ROS builds must be verified on the actual target.
