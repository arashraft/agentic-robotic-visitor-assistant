# Agentic Robotic Visitor Assistant

A **Unitree Go1 EDU visitor assistant for a research lab**: ask a question aloud, get an answer from reviewed lab documents, or authorize the robot to consult a human supervisor and bring back a confirmed reply. This repository contains the software that connects that conversation to the people and movement around it.

## [Open the interactive project website →](https://arashraft.github.io/agentic-robotic-visitor-assistant/)

Explore the project architecture, detailed dialogue engine, knowledge base, installation guide, and instructions for modifying or extending each module. The website includes interactive diagrams, searchable source code, and module navigation.

The project brings together conversation and physical interaction. It connects a local language model with speech, document retrieval, person recognition and navigation on a **Jetson AGX Orin running ROS 2 Humble**. The code covers the complete interaction: noticing a request, approaching a person, holding a conversation, consulting someone else when authorized, and delivering the result.

The main design challenge is keeping that interaction coherent as the robot changes location and speaking partner. It must remember whose question it is carrying, which person was selected to answer it, what the visitor authorized, and which messages have actually been delivered. Those responsibilities shape the dialogue engine, mission logic and identity checks throughout the project.

**[Architecture](docs/architecture.md) · [Requirements](docs/requirements.md) · [Install](docs/installation.md) · [Use the robot](docs/usage.md) · [Module reference](docs/modules.md) · [Modify or extend](docs/development.md)**

## Choose a starting point

| You want to… | Start here | What you will find |
| --- | --- | --- |
| Understand the design | [Architecture](docs/architecture.md) | Responsibilities, process boundaries and the path of a question |
| Run the project | [Installation](docs/installation.md) | Requirements, environments, models and checks before operation |
| Change or add a behavior | [Modify & extend](docs/development.md) | Goal-based edit paths, connected code and verification examples |

## What the robot does

The visitor assistant has two main ways to help. It can explain information already available in reviewed lab documents, and it can help a visitor obtain a response from an appropriate human contact. The supplied knowledge base describes the lab, people, projects and research; it is stored as readable Markdown so a maintainer can review and update the information.

For a question, the dialogue engine interprets what the visitor means and retrieves relevant passages before composing an answer. Follow-up questions can refer to the ongoing subject. General explanations are distinguished from claims supported by the lab's documents, and missing lab information should remain uncertain. This process is called **retrieval-augmented generation (RAG)**: the model receives selected reference material alongside the question.

A visitor can also ask who to consult or ask the robot to take a question to a supervisor. Here, a supervisor is a configured human contact whose appearance has been enrolled and whose availability has been selected for the run. The consultation keeps the question, recipient and visitor's authorization together. The supervisor's confirmed answer belongs to that exchange; it is not automatically added to the permanent knowledge base.

## A typical visitor interaction

Imagine a visitor asking about a lab project, then wanting a researcher’s advice on an idea. The five stages below follow that question through the intended interaction.

1. **Request attention.** The visitor raises an open palm or waves. The camera system associates the gesture with a visible person, and the mission approaches that person through the navigation stack.
2. **Ask a question.** The visitor speaks. The speech module produces text, the dialogue engine searches the knowledge base, and the robot speaks its answer. The visitor can ask follow-up questions.
3. **Request human input.** The visitor asks for a supervisor's help with a specific question. The system identifies a documented contact, checks availability, and records the question and authorization before beginning the consultation.
4. **Consult the supervisor.** The robot finds the selected enrolled person, presents the saved question and listens to the reply. It reads the reply back for confirmation so a transcription error can be corrected before the answer is carried back.
5. **Return and respond.** The robot reacquires the original visitor and delivers the confirmed response. The interaction can then continue or end.

The visitor's question stays attached to the same consultation through these steps. Changing the subject, declining an offer, losing sight of a person or interrupting speech changes what the system is allowed to do next. The detailed module pages explain those branches.

## How it is designed

The **mission** coordinates the overall interaction: who the robot is attending to, which step is active and where it needs to go next. The **dialogue engine** handles the meaning of the conversation and proposes answers or consultation actions. Its output passes through explicit state and identity checks before the physical flow advances.

In this project, *agentic* refers to coordinating a task across several steps and tools while retaining its context. The language model helps interpret requests, compose answers and select among documented contacts. Ordinary application code manages authorization, delivery, person binding and movement. The language model does not send motor commands.

```mermaid
flowchart TD
    O[Operator console] --> M[Robot mission]
    P[People and gestures] --> M
    E[Enrollment and availability] --> M
    M --> D[Dialogue and consultation]
    D --> K[Knowledge retrieval]
    D --> A[Speech and playback]
    M --> N[Navigation and following]
    N --> G[Guarded Go1 driver]
```

| Part of the system | Role in the interaction |
| --- | --- |
| People and gestures | Detect a request for attention, associate it with a person, and supply observations used to recognize or reacquire the visitor and supervisor |
| Enrollment and availability | Connect a configured supervisor to a stored appearance record and indicate who is available for the current run |
| Dialogue and knowledge retrieval | Interpret questions and follow-ups, find relevant information, compose responses and prepare a question for the appropriate contact |
| Speech and delivery | Listen, transcribe, speak, confirm a supervisor's reply and track whether saved speech finished playing |
| Robot mission | Coordinate the visitor conversation, supervisor visit, return journey and handling of interruptions |
| Navigation and driver | Turn the selected target into movement while applying room boundaries, obstacle checks, command freshness and operator-control requirements |

These components run in separate processes where their dependencies or timing require it. Slow speech or language-model inference is kept outside the navigation tick. A generated response becomes delivered conversation state only after playback is acknowledged; in robot operation, delivery also checks that the expected person is still the target.

The [architecture document](docs/architecture.md) expands this overview into process diagrams, interfaces and state ownership. [Dialogue architecture](docs/dialogue-architecture.md) shows the turn graph, model/retrieval connections and speech delivery boundary together. The [dialogue engine reference](docs/modules/dialogue.md) explains its decision graph, question binding, retrieval and recovery in detail.

## What is included in this repository

The repository includes the visitor application, the native ROS navigation and identity stack, supervisor enrollment, shared audio components, configuration, installation and model-preparation scripts, and tests. It also includes the reviewed lab knowledge base, instructions for maintaining and indexing it, and documentation for using or modifying each main module. The interactive guide and GitHub Markdown pages present the same project documentation.

The system uses pretrained language, speech, retrieval and vision models. Speech, document retrieval and language-model inference are configured to run locally on the Jetson. Model preparation is a separate installation step; most weights and vendor dependencies are obtained separately, as explained below.

You can explore the conversation in text or stationary audio mode before running the moving robot. You can also adapt the knowledge base for another lab, change dialogue behavior, or extend a module through its documented interfaces. The supplied deployment targets this Go1/Jetson setup and a configured indoor area; a different robot or venue requires corresponding hardware, configuration and integration work.

## Requirements and installation

| Layer | Project target |
| --- | --- |
| Robot and compute | Unitree Go1 EDU and Jetson AGX Orin |
| Sensors and audio | Front ZED X; USB microphone/speaker; optional calibrated RealSense D435i |
| Operating environment | Ubuntu 22.04, Python 3.10, ROS 2 Humble, JetPack GPU stack |
| Native dependencies | ZED SDK/ROS wrapper, Unitree arm64 SDK, Nav2 and C++ build tools |
| Inference | Local Ollama/Qwen, Whisper, Piper, MiniLM retrieval and TensorRT identity models |
| Operator | Windows PowerShell/OpenSSH console with a network link to the Jetson |

The repository does not contain the OS, vendor SDK installation, GPU wheels, private identity galleries or most model weights. [Requirements](docs/requirements.md) lists exact environment pins and what each component needs. [Installation](docs/installation.md) covers platform preparation, Python environments, assets, native build and diagnostics in order.

From the repository root, inspect source and the installation plan:

```bash
python3 scripts/verify_source.py
python3 scripts/setup.py
```

The second command prints a plan. Applying it requires the documented Jetson prerequisites and local compatible GPU wheels. The installer refuses occupied deployment directories; it is not an automatic upgrade of an existing robot.

## Run the project

After installation, use [stationary conversation](docs/usage.md#stationary-speech-test), then [supervisor enrollment](docs/usage.md#enroll-the-supervisor-first), then the [moving mission](docs/usage.md#moving-visitor-assistant-run).

| Entry point | Purpose |
| --- | --- |
| `app/run.sh chat` | Jetson text dialogue with knowledge retrieval |
| `app/run.sh audio` | Jetson stationary speech dialogue |
| `app/robot_console.ps1 -Observe` | Camera gesture observation from the operator console |
| `app/robot_console.ps1` | Operator-controlled moving robot session |
| `native/supervisor_enrollment/run_enrollment.sh` | Guided supervisor enrollment on the Jetson |

Use the full commands and readiness checks in [usage](docs/usage.md); paths above are source locations, not substitutes for deployment setup.

## Where to find each main module

| Module | Code entry | Documentation |
| --- | --- | --- |
| Dialogue / LLM | [engine.py](app/fast_agent/engine.py) | [Use and modify](docs/modules/dialogue.md) |
| Knowledge / RAG | [knowledge.py](app/fast_agent/knowledge.py) | [Use and modify](docs/modules/knowledge.md) |
| Supervisor consultation | [consultation.py](app/fast_agent/consultation.py) | [Use and modify](docs/modules/consultation.md) |
| Speech / playback | [controller.py](app/audio_agent/controller.py) | [Use and modify](docs/modules/audio.md) |
| Robot mission / interaction | [robot_main.py](app/robot_main.py) | [Use and modify](docs/modules/mission.md) |
| Gestures | [requests.py](native/visitor_assistant_demo/requests.py) | [Use and modify](docs/modules/gestures.md) |
| People / identity | [embedding_worker.py](native/src/go1_navigation/scripts/embedding_worker.py) | [Use and modify](docs/modules/perception.md) |
| Enrollment / roster | [enroll.py](native/supervisor_enrollment/enroll.py) | [Use and modify](docs/modules/enrollment.md) |
| Navigation / following | [people_mission.py](native/src/go1_navigation/scripts/people_mission.py) | [Use and modify](docs/modules/navigation.md) |
| Driver / motion guards | [go1_driver.cpp](native/src/go1_navigation/src/go1_driver.cpp) | [Use and modify](docs/modules/driver.md) |
| Launch / worker transport | [client.py](app/robot_agent/client.py) | [Use and modify](docs/modules/workers.md) |
| State / diagnostics | [storage.py](native/visitor_assistant_demo/storage.py) | [Use and modify](docs/modules/state.md) |
| Installation / asset tooling | [setup.py](scripts/setup.py) | [Use and modify](docs/modules/setup.md) |

## Repository layout

| Directory | Contents |
| --- | --- |
| `app/` | Dialogue, retrieval, speech coordination and physical-mission adapters |
| `native/` | ROS navigation, identity inference, enrollment and Go1 driver |
| `shared_audio/` | Shared microphone/playback code and speech/text model settings |
| `scripts/` | Installation, model preparation, checks and documentation builders |
| `requirements/`, `config/` | Environment pins, asset metadata and source fingerprints |
| `docs/` | Architecture, setup, operation, module reference and offline documentation |
| `tests/` | Repository contract tests; application/native tests live with their subsystems |
| `examples/` | Knowledge-document template |

## Development and verification

Choose a goal in [Modify & extend](docs/development.md#common-changes) for the exact edit path, connected files and acceptance checks. The guide includes a complete read-only worker extension with its test, plus paths for knowledge, dialogue, supervisors, speech, perception and navigation.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements/review.txt
.venv/bin/python scripts/test.py --with-native
```

The Linux host tests require Bash and g++ and run without connecting to the robot. See [Modify & extend](docs/development.md#verify-and-prepare-a-change) for targeted tests, deployment checks and examples of changes to knowledge, dialogue and mission behavior. Run GPU inference, sensor and movement checks on the target hardware.

This is a project-specific robot implementation with an expected `/mnt/nvme` layout, configured supervisor IDs and a flat-room navigation envelope. Porting it to another deployment requires adapting those contracts. Hardware performance and mission reliability must be checked on the target robot.

## Browse the documentation interactively

Visit the [interactive project guide](https://arashraft.github.io/agentic-robotic-visitor-assistant/) for interactive architecture diagrams, module navigation, searchable source and copyable commands. For an offline copy, download or clone this repository and open `docs/index.html` in your browser. The Markdown pages provide the same project documentation directly in the repository.

## Demonstration video

**Soon to be published.** The demonstration will show a visitor conversation, supervisor consultation and return to the visitor. [Open the demonstration page](https://arashraft.github.io/agentic-robotic-visitor-assistant/#demo-video).

## License

Original project code without a separate license notice is MIT licensed. The native ROS package retains its Apache-2.0 declaration. Third-party software and models have separate terms; see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
