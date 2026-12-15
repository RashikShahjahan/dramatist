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

    def __call__(self, texts):
        batches = []
        for start in range(0, len(texts), 32):
            tokens = self.tokenizer.encode_batch(texts[start : start + 32])
            mask = np.array([t.attention_mask for t in tokens], dtype=np.int64)
            inputs = {
                "input_ids": np.array([t.ids for t in tokens], dtype=np.int64),
                "attention_mask": mask,
                "token_type_ids": np.array([t.type_ids for t in tokens], dtype=np.int64),
            }
            (hidden,) = self.session.run(["last_hidden_state"], {k: inputs[k] for k in self.inputs})
            # Mean pooling over real tokens. The simulator L2-normalizes for cosine.
            batches.append((hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1)[:, None])
        return np.concatenate(batches)
