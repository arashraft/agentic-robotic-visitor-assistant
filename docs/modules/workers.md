# Launch and worker processes

The project runs several long-lived workers because ROS, speech, retrieval and identity inference have different environments and timing needs. This module starts those processes, sends named operations and matches each result to the request that produced it.

Read this page when adding an operation or diagnosing a timeout. [Dialogue](dialogue.md) and [audio](audio.md) can take time to respond; the [mission](mission.md) must continue its own tick while waiting. Process ownership, request IDs and cancellation rules keep late results from becoming new work.

[Architecture](../architecture.md) · [All modules](../modules.md) · [Development](../development.md)

## Process boundaries are dependency boundaries

System Python owns ROS callbacks and the mission tick. The dialogue environment owns LangGraph and the Ollama client. The audio/inference environment owns speech, gesture and text-model dependencies. The people environment owns the recognition backend and its GPU/ROS libraries. Interpreter/environment selection is part of launching each component, not merely a convenience for development.

`robot_console.ps1 → robot_remote.sh → robot_main.py` is the operator-to-mission chain. `MissionClient` starts explicit dialogue/vision worker commands. The dialogue stack uses speech and text-retrieval workers as needed. The native systemd service has its own lifetime; the laptop heartbeat grants the live motion lease separately.

## Resident request lifecycle

| Stage | Contract |
| --- | --- |
| Submit | One outstanding operation per resident client; assign a request ID |
| Dispatch | Worker validates/executes the operation and produces one matched response |
| Success | Client returns the response `data` |
| Completed audio error | Matched error establishes that the operation ended; caller may recover |
| Malformed/missing/mismatched ID or timeout | Completion is unknown; terminate the worker process group |

Read [ResidentClient](../../native/visitor_assistant_demo/resident_client.py#L17) and the receiving worker together. JSON lines on stdout are the protocol; diagnostics belong in logs/stderr. Killing only a parent while a child continues recording or playing is insufficient, which is why process-group ownership matters.

The text-retrieval protocol is a separate implementation using `id` and `op`. Do not copy a `request_id` envelope from `ResidentClient` into that worker without changing both endpoints. Ollama is another boundary again: local HTTP streaming with its own lock/deadline/recovery path in `model.py`.

## Add an operation

Define the caller's input, response and maximum duration first. Implement the receiving dispatcher and its completed-error path, preserve request correlation, then connect the result to the owning controller/flow. Decide what an interrupted job means before allowing retries. Read-only inference can often be requested again, while an uncertain speech operation needs delivery reconciliation so the audience is not told the same result twice by assumption.

Environment changes should be tested through the same launch chain the user runs. A successful import in a shell with a different Python executable does not establish worker readiness.

## Implementation

| File | Responsibility |
| --- | --- |
| [app/robot_console.ps1](../../app/robot_console.ps1) | Windows modes, SSH startup and heartbeat |
| [app/robot_remote.sh](../../app/robot_remote.sh) | Integration preflight and coordinated launch |
| [app/robot_agent/client.py](../../app/robot_agent/client.py) | MissionClient: explicit dialogue/gesture subprocesses |
| [app/robot_worker.py](../../app/robot_worker.py) | Dialogue bridge request dispatcher |
| [native/visitor_assistant_demo/resident_client.py](../../native/visitor_assistant_demo/resident_client.py) | ResidentClient JSON-lines protocol |
| [native/go1_nav_service.py](../../native/go1_nav_service.py) | Native systemd service lifecycle |

## Inputs, outputs and connections

| Boundary | Contract |
| --- | --- |
| Receives | Launch options or operation dict with op/request_id |
| Connects | System ROS mission to dialogue, gesture, speech and retrieval environments |
| Returns | Matching data/error response, or closes an uncertain worker after failure |

## Use this module

Use `app/run.sh` for installed stationary commands and `robot_console.ps1` for operator modes. [Installation](../installation.md) lists fixed environment paths. Read the launch chain before starting a worker manually: interpreter selection and environment setup are part of its contract.

## Modify or extend

For a new operation, implement caller and receiver with matching request IDs, bounded time and one response per completed request. Keep diagnostic output out of the JSON protocol stream. Add success/error/timeout tests; do not reuse a worker with an unknown running job. If changing deployment paths, update launchers and setup/environment helpers together.

Choose the intended result below. Each linked guide gives the edit order, connected files and acceptance checks.

| Desired change | Follow this path | Step-by-step guide |
| --- | --- | --- |
| Add a tool or worker operation | Caller → `Bridge.operation` → correlated result | [Worked code extension](../development.md#add-a-worker-operation) |
| Select another model for the robot worker | Launcher/client arguments → worker parser → `Model` | [Language model integration](../development.md#replace-the-language-model) |
| Move paths or add a dependency | Environment owner → actual launch chain → readiness check | [Deployment changes](../development.md#change-dependencies-or-deployment-paths) |

## Verify a change

From the repository root, after creating the [development environment](../development.md):

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_runtime_contracts.py'
PYTHONPATH=app:native .venv/bin/python -m unittest discover -s app/tests -p 'test_transport.py'
```

## Diagnose a failure

An audio device error with a matched completed response is different from a protocol timeout. Inspect worker logs and request IDs. Closing a log viewer does not stop the native service.
