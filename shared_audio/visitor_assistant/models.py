"""Local CUDA ONNX encoder and reranker; no downloads or package changes at runtime."""

import hashlib
from pathlib import Path
import numpy as np


class OnnxTextModel:
    """Load one frozen encoder or reranker and verify that CUDA is available.

    embedding=True returns normalized sentence vectors; otherwise run returns
    reranker logits. Both paths preserve the model/tokenizer signature for caching.
    """

    def __init__(self, directory, require_cuda=True, embedding=False):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        directory = Path(directory)
        model = directory / 'onnx/model.onnx'
        if not model.is_file() or not (directory / 'tokenizer.json').is_file():
            raise RuntimeError(
                'Prepare text assets with the repository scripts/models.py --apply command first'
            )
        providers = ort.get_available_providers()
        if require_cuda and 'CUDAExecutionProvider' not in providers:
            raise RuntimeError(
                'Existing ONNX Runtime has no CUDA provider. See docs/installation.md for a compatible Jetson GPU wheel.'
            )
        chosen = (
            ['CUDAExecutionProvider', 'CPUExecutionProvider']
            if 'CUDAExecutionProvider' in providers
            else ['CPUExecutionProvider']
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), sess_options=options, providers=chosen)
        self.providers = self.session.get_providers()
        if require_cuda and 'CUDAExecutionProvider' not in self.providers:
            raise RuntimeError('ONNX session fell back to CPU')
        self.tokenizer = Tokenizer.from_file(str(directory / 'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=256 if embedding else 384)
        self.tokenizer.enable_padding(pad_id=0, pad_token='[PAD]')
        self.embedding = embedding
        self.signature = hashlib.sha256(
            model.read_bytes() + (directory / 'tokenizer.json').read_bytes()
        ).hexdigest()

    def run(self, items):
        """Tokenize a batch, execute ONNX and pool/normalize only the encoder output."""
        enc = self.tokenizer.encode_batch(items)
        arrays = {
            'input_ids': np.array([e.ids for e in enc], dtype=np.int64),
            'attention_mask': np.array([e.attention_mask for e in enc], dtype=np.int64),
            'token_type_ids': np.array([e.type_ids for e in enc], dtype=np.int64),
        }
        inputs = {i.name: arrays[i.name] for i in self.session.get_inputs()}
        outputs = self.session.run(None, inputs)
        if self.embedding:
            hidden = outputs[0]
            if hidden.ndim == 3:
                mask = arrays['attention_mask'][..., None]
                hidden = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)
            if hidden.ndim != 2:
                raise ValueError('Unexpected embedding output shape')
            return hidden / np.maximum(np.linalg.norm(hidden, axis=1, keepdims=True), 1e-12)
        return np.asarray(outputs[0]).reshape(-1)

    def encode(self, texts):
        return np.concatenate([self.run(texts[i : i + 8]) for i in range(0, len(texts), 8)], axis=0)

    def score(self, pairs):
        return np.concatenate([self.run(pairs[i : i + 8]) for i in range(0, len(pairs), 8)], axis=0)
