"""Adapter for the report's model (C1, C2). NOT RUN in this build: the model was not fetched.
Use: --embedder code/hf_embedder.py:embed, with BERT_MODEL set to a local copy of BERT for Patents
(for example a download of the Hugging Face repository anferico/bert-for-patents) and BERT_POOLING = mean or cls."""
import os
import numpy as np


def embed(texts, batch=256):
    import torch
    from transformers import AutoTokenizer, AutoModel
    name = os.environ["BERT_MODEL"]
    pooling = os.environ.get("BERT_POOLING", "mean")
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(texts), batch):
            enc = tok(texts[s:s + batch], padding=True, truncation=True, max_length=128, return_tensors="pt")
            h = model(**enc).last_hidden_state
            if pooling == "cls":
                v = h[:, 0]
            else:
                m = enc["attention_mask"].unsqueeze(-1).float()
                v = (h * m).sum(1) / m.sum(1)
            out.append(v.float().numpy())
    return np.vstack(out)
