"""UniXcoder encoder-only tokenization and mean pooling."""

import numpy as np
import torch
from transformers import RobertaConfig, RobertaModel, RobertaTokenizer


class UniXcoderEncoder:
    def __init__(self, model_id, revision, device, offline, max_tokens):
        options = {"revision": revision, "local_files_only": offline}
        self.tokenizer = RobertaTokenizer.from_pretrained(model_id, **options)
        self.tokenizer.add_tokens(["<mask0>"], special_tokens=True)
        config = RobertaConfig.from_pretrained(model_id, **options)
        # The upstream encoder-only wrapper supplies a bidirectional mask even
        # though it also supports generation. A noncausal model with masked keys
        # gives the same positions used in the pooled output.
        config.is_decoder = False
        self.model = RobertaModel.from_pretrained(model_id, config=config, **options).to(device).eval()
        self.device = device
        self.max_tokens = max_tokens

    def tokenize(self, text):
        tokenizer = self.tokenizer
        code = tokenizer.tokenize(text)[:self.max_tokens - 4]
        tokens = [tokenizer.cls_token, "<encoder-only>", tokenizer.sep_token, *code, tokenizer.sep_token]
        return tokenizer.convert_tokens_to_ids(tokens)

    @torch.inference_mode()
    def encode(self, texts, batch_size):
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = [self.tokenize(text) for text in texts[start:start + batch_size]]
            length = max(len(ids) for ids in batch)
            pad_id = self.tokenizer.pad_token_id
            ids = torch.tensor([row + [pad_id] * (length - len(row)) for row in batch], device=self.device)
            mask = ids.ne(pad_id)
            hidden = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
            mean = (hidden * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1).unsqueeze(-1)
            vectors.append(torch.nn.functional.normalize(mean, dim=1).cpu().numpy())
        return np.concatenate(vectors, axis=0)
