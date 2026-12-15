"""CPU sentence embeddings from a pinned Hugging Face ONNX token encoder."""

import numpy as np


class SentenceEncoder:
    def __init__(self, model, revision, max_length):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        def download(name):
            return hf_hub_download(model, name, revision=revision)

        self.tokenizer = Tokenizer.from_file(download("tokenizer.json"))
        self.tokenizer.enable_padding()
        self.tokenizer.enable_truncation(max_length=max_length)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            download("onnx/model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.inputs = [x.name for x in self.session.get_inputs()]

    def _pool(self, tokens):
        mask = np.array([t.attention_mask for t in tokens], dtype=np.int64)
        inputs = {
            "input_ids": np.array([t.ids for t in tokens], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.array([t.type_ids for t in tokens], dtype=np.int64),
        }
        (hidden,) = self.session.run(["last_hidden_state"], {k: inputs[k] for k in self.inputs})
        return (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1)[:, None]

    def __call__(self, texts):
        return np.concatenate(
            [
                self._pool(self.tokenizer.encode_batch(texts[start : start + 32]))
                for start in range(0, len(texts), 32)
            ]
        )

    def document(self, text):
        """Include all windows of a conversation, weighted by unpadded length."""
        first = self.tokenizer.encode(text)
        windows = [first, *first.overflowing]
        vectors = np.concatenate(
            [self._pool(windows[i : i + 32]) for i in range(0, len(windows), 32)]
        )
        mean = np.average(vectors, axis=0, weights=[sum(t.attention_mask) for t in windows])
        norm = np.linalg.norm(mean)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Expected a finite, nonzero document embedding")
        return mean / norm
