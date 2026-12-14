# People and identity

The people pipeline helps the robot recognize and reacquire the visitor or supervisor it is interacting with. It associates a camera image with the correct observation, computes body or face appearance vectors, and compares them with compatible stored records.

An appearance vector is a numeric description produced by a particular model; it is not a person’s configured name. [Enrollment](enrollment.md) connects a supervisor to an appearance record, and the [mission](mission.md) uses fresh observations to maintain the physical binding. The capture and compatibility checks below explain why a matching track number or vector length alone is insufficient.

[Architecture](../architecture.md) · [All modules](../modules.md) · [Development](../development.md)

## Capture association before recognition

[Worker.receive](../../native/src/go1_navigation/scripts/embedding_worker.py#L164) accepts `CAPTURE_V1`/`CAPTURE_V2` requests only while the worker is ready and idle. It checks request timestamp freshness before matching an RGB frame. RGB and object detections arrive on independent ROS subscriptions, so the worker briefly waits for the corresponding image rather than assuming their arrival order.

```mermaid
flowchart TD
    R[Capture request] --> J[Match image and geometry]
    J --> B[Body crop and embedding]
    J --> F[Find uniquely owned face]
    F -->|Usable face| E[Face embedding]
    F -->|Missing or ambiguous| O[Body only]
    B --> G[Compatible gallery comparison]
    E --> G
    O --> G
    G --> M[Recognition result to mission]
```

| Check | Code behavior in this source |
| --- | --- |
| Request freshness | Accept clock age between -0.02 and 0.4 seconds |
| RGB/object association | Match within 60 ms; wait at most 0.25 seconds for the image |
| Camera information | Image frame ID and dimensions must match camera intrinsics |
| Selected person | Exactly one box with the requested target ID |
| Body crop ownership | Reject if another body overlaps more than 25% of the selected box area |
| Scale | Validate object-image scale before transforming boxes |

These are association checks, not recognition confidence thresholds. [Worker.infer](../../native/src/go1_navigation/scripts/embedding_worker.py#L211) produces the body embedding first. Missing, blurred, low-resolution or unavailable optional face input does not discard a valid body embedding. The result records `face_reason`, capture timestamps, model key, backend and inference metrics so consumers can distinguish body-only success from face-assisted evidence.

## ZED and optional RealSense face paths

With ZED, a detected face center must have exactly the selected body as its owner. With RealSense, the worker validates calibration stream sizes/intrinsics, takes valid depth near the face, projects the point through the measured camera transform into ZED, and checks ownership there. A face seen by one camera is not attached to the nearest name or body by assumption. Inspect [Worker.associated_faces](../../native/src/go1_navigation/scripts/embedding_worker.py#L276) before changing either camera path.

## Gallery comparison

[RecognitionGallery.recognition_candidate](../../native/src/go1_navigation/scripts/recognition_gallery.py#L115) normalizes vectors and compares them only within a compatible model space. It uses the best matching stored body/face views, rather than averaging opposite body poses into one template.

| Result path | Condition and meaning |
| --- | --- |
| Provisional body match | Top body score exceeds its revisit threshold and margin over the runner-up |
| Face-assisted body match | A candidate has adequate body support plus a face score/margin passing the face policy |
| Ambiguous existing person | A record is too similar to treat safely as a distinct new person, but recognition is not decisive |
| Below threshold / empty gallery | No accepted candidate; mission handles the next recognition/enrollment step |

The provisional candidate is not the whole encounter proof. Revisit logic, continuity and the mission's stopped proof still matter. Persistently enrolled supervisors have a distinct retention policy; ordinary body records are time-limited in scoring (two hours in this implementation). Re-capture/model changes can invalidate a previous binding even when the display name stays the same.

## Changing the perception model

The contract spans preprocessing, output dimension/normalization, TensorRT engine identity, recognition thresholds and stored gallery metadata. Update these together and rebuild numerically checked target engines. A detector improvement does not repair stale capture association; a face-model improvement does not justify attaching a face through ambiguous geometry. Measure inference speed and recognition behavior on the target after offline checks.

## Implementation

| File | Responsibility |
| --- | --- |
| [native/src/go1_navigation/scripts/embedding_worker.py](../../native/src/go1_navigation/scripts/embedding_worker.py) | ROS request loop and image/track ownership |
| [native/src/go1_navigation/scripts/recognition_profile.py](../../native/src/go1_navigation/scripts/recognition_profile.py) | Model identity and policy/gallery selection |
| [native/src/go1_navigation/scripts/recognition_gallery.py](../../native/src/go1_navigation/scripts/recognition_gallery.py) | Stored appearance vectors and comparisons |
| [native/src/go1_navigation/scripts/embedding_geometry.py](../../native/src/go1_navigation/scripts/embedding_geometry.py) | Crop geometry and capture association |
| [native/src/go1_navigation/scripts/gpu_embeddings.py](../../native/src/go1_navigation/scripts/gpu_embeddings.py) | TensorRT body and face model backend |
| [native/src/go1_navigation/scripts/trt_engine.py](../../native/src/go1_navigation/scripts/trt_engine.py) | TensorRT execution support |
| [native/tools/setup_people_gpu.py](../../native/tools/setup_people_gpu.py) | Build and numerically check target engines |

## Inputs, outputs and connections

| Boundary | Contract |
| --- | --- |
| Receives | ROS images/camera information, tracks and embedding requests |
| Uses | OSNet body embeddings, SCRFD face detection, ArcFace face embeddings and a compatible gallery |
| Publishes | Embedding results/status for the mission and enrollment consumers |

## Use this module

The integrated launcher starts the people worker with the appropriate environment and model directory. Use [model preparation](../installation.md#prepare-models) before [enrollment](../usage.md#enroll-the-supervisor-first). ZED is the default face source; the optional RealSense path requires measured calibration.

## Modify or extend

Read recognition profile/policy and geometry before inference internals. To replace a model, change preprocessing, builder/reference checks and model signature together; numerically validate the new engines on target and re-enroll incompatible galleries. For association changes, test capture-time pose, ambiguity and body/face ownership separately from image quality metrics.

Choose the intended result below. Each linked guide gives the edit order, connected files and acceptance checks.

| Desired change | Follow this path | Step-by-step guide |
| --- | --- | --- |
| Replace body/face inference | Preprocessing → engine/reference check → model key → gallery | [Model replacement](../development.md#replace-an-identity-model) |
| Change stored appearance or binding fields | Gallery owner → schema validation → enrollment/resume | [State compatibility](../development.md#change-persisted-state) |

## Verify a change

From the repository root, after creating the [development environment](../development.md):

```bash
.venv/bin/python native/tools/test_offline.py
```

## Diagnose a failure

Model mismatch requires compatible enrollment, not a forced name assignment. Ambiguous geometry should defer recognition. Host tests with synthetic vectors do not establish live face/body recognition accuracy or GPU latency.
