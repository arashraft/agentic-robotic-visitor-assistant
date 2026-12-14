# Models and reproducibility

| Component | Source selection | Reproduction evidence |
| --- | --- | --- |
| Dialogue | Ollama `qwen3:4b-instruct-2507-q4_K_M` | Default local dialogue model tag |
| Encoder | `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | Pinned repository metadata, ONNX hash enforced by preparation helper |
| Reranker | `cross-encoder/ms-marco-MiniLM-L6-v2`, revision `233902d25c440f23af6f7d6e94d2946bac0bee0a` | Pinned metadata and ONNX hash |
| Whisper | `Systran/faster-whisper-medium.en` | Configured model name; upstream revision recorded on fresh download |
| Piper | `rhasspy/piper-voices`, `en/en_US/amy/low` | Voice configuration hash checked; downloaded weight revision/hash recorded |
| Body | Derived OSNet x1.0 MSMT17 ONNX | Bundled SHA256 is pinned in asset metadata; source/export provenance included |
| Face | InsightFace buffalo_l SCRFD-10G + ArcFace R50 | Identity builder verifies official archive and individual ONNX hashes |
| Gestures | OpenCV Zoo MediaPipe palm/hand ONNX | Pinned URLs, commit and SHA256 enforced |

`config/model-assets` contains model metadata, not an assertion that a fresh GPU engine has been built. `native/tools/setup_people_gpu.py` builds and numerically checks TensorRT engines on the target hardware. Do not reuse an unrelated engine binary solely because its filename matches.



Upstream references: [encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [reranker](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), [Whisper conversion](https://huggingface.co/Systran/faster-whisper-medium.en), [Piper voice](https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/amy/low), [InsightFace](https://github.com/deepinsight/insightface), [OSNet](https://huggingface.co/kaiyangzhou/osnet), [OpenCV Zoo](https://github.com/opencv/opencv_zoo).
