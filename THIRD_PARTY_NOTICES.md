# Third-party and existing license notices

The top-level MIT license applies to original code/documentation without a separate notice. The ROS package `native/src/go1_navigation/package.xml` declares Apache-2.0; that declaration is preserved and its license text is in `native/LICENSE`. Dependencies, research content and models are not relicensed by the top-level license.

- **InsightFace**: the notice in `native/licenses/INSIGHTFACE_MODEL_NOTICE.txt` and [upstream terms](https://github.com/deepinsight/insightface#license) distinguish code from pretrained models. The buffalo_l face weights are for **non-commercial research only**. They are downloaded separately; the MIT source license does not grant unrestricted model use.
- **OSNet**: a derived ONNX graph is bundled because its hash matches the current model manifest. `native/assets/osnet_provenance.json` identifies the upstream architecture, weight URL, hashes and export. Keep `native/licenses/OSNET_CODE_LICENSE.txt` (Kaiyang Zhou) and review upstream model/dataset permissions for your use.
- **OpenCV Zoo / MediaPipe gesture assets**: downloads are pinned in `config/model-assets/gestures/manifest.json`. Preserve the [upstream model directory notices](https://github.com/opencv/opencv_zoo/tree/main/models).
- **MiniLM encoder/reranker**: upstream Hugging Face model repositories/revisions are listed in `docs/models.md`; model assets retain those repositories' terms.
- **Whisper / Piper**: code and voice/model permissions are separate. The speech preparation helper saves Piper's `MODEL_CARD` alongside the downloaded voice. Review the [voice card](https://huggingface.co/rhasspy/piper-voices/blob/main/en/en_US/amy/low/MODEL_CARD).
- **Unitree SDK, ROS/Nav2, ZED SDK/wrapper, TensorRT/CUDA and Ollama**: external dependencies retain their own licenses and distribution conditions. They are not included as MIT-licensed binaries in this repository.
- The native source retains notices for older recognition compatibility branches even though the documented launch uses the TensorRT profile. Their presence is not an instruction to download or activate those older weights.

The sample knowledge base contains source-attributed lab/research summaries and names. The code license does not transfer rights to external papers or source websites.

## Documentation fonts

The offline guide bundles Lora (Cyreal), IBM Plex Sans (IBM / Bold Monday) and DM Mono (Colophon Foundry), each under the SIL Open Font License 1.1. Original license notices are included in `docs/assets/fonts/`. These fonts are packaged as WOFF and embedded in the generated HTML so the guide needs no external font service.
