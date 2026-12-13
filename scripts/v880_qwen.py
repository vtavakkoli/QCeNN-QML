"""Frozen Qwen teacher and matched multiple-choice reference for V8.8."""
import hashlib
import inspect
import json

import torch

MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
TASKS = ("piqa", "mmmlu-de", "mmlu-redux-ok", "ceval", "mmlu-pro", "mmlu-prox-de", "supergpqa")


def digest(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def item_hash(r):
    return digest([r["question"], r["choices"], int(r["gold"])])


class Reference:
    def __init__(self, path, device, precision, max_context=4096, cached=True):
        from transformers import AutoTokenizer, AutoModelForImageTextToText
        self.device = torch.device(device)
        self.max_context = max_context
        self.cached = cached
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        dtype = {"bf16":torch.bfloat16, "fp32":torch.float32}[precision]
        self.model = AutoModelForImageTextToText.from_pretrained(
            path, dtype=dtype, attn_implementation="sdpa", local_files_only=True
        ).to(self.device).eval().requires_grad_(False)
        if self.model.config.text_config.model_type != "qwen3_5_text":
            raise ValueError("Expected Qwen3.5 text backbone")
        self.cache_name = ("cache" if "cache" in inspect.signature(self.model.forward).parameters
                           else "past_key_values")

    def tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def prefix(self, prompt):
        chat = self.tokenizer.apply_chat_template(
            [{"role":"user","content":prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        return self.tokens(chat)

    @torch.inference_mode()
    def score(self, prompt, choices):
        prefix = self.prefix(prompt)
        ends = [self.tokens(text) for text in choices]
        if not ends or not all(ends) or len(prefix)+max(map(len, ends)) > self.max_context:
            raise ValueError("Empty option or context budget exceeded")
        if not self.cached:
            scores = []
            for end in ends:
                seq = torch.tensor([prefix+end], device=self.device)
                values = self.model(input_ids=seq, use_cache=False, logits_to_keep=len(end)+1)
                lp = values.logits[0,:-1].float().log_softmax(-1)
                scores.append(float(lp.gather(1, seq[:, -len(end):].T).mean()))
            return scores
        # The next-token distribution belongs to the prompt, shared across options.
        x = torch.tensor([prefix], device=self.device)
        pre = self.model(input_ids=x, use_cache=True, logits_to_keep=1)
        first = pre.logits[0,-1].float().log_softmax(-1)
        n = len(ends)
        length = max(map(len, ends))
        targets = torch.tensor([e+[0]*(length-len(e)) for e in ends], device=self.device)
        sums = first[targets[:,0]]
        counts = torch.tensor(list(map(len, ends)), device=self.device)
        if length > 1:
            cache = getattr(pre, "cache", None)
            if cache is None:
                cache = pre.past_key_values
            cache.reorder_cache(torch.zeros(n, device=self.device, dtype=torch.long))
            # Right padding follows the last scored token. The model is causal.
            for k in range(0, length-1, 32):
                inputs = targets[:,k:min(k+32,length-1)]
                out = self.model(input_ids=inputs, use_cache=True,
                                 **{getattr(self, "cache_name", "past_key_values"):cache})
                updated = getattr(out, "cache", None)
                if updated is None:
                    updated = getattr(out, "past_key_values", None)
                if updated is not None:
                    cache = updated
                lp = out.logits.float().log_softmax(-1)
                stop = k+inputs.size(1)+1
                token_lp = lp.gather(-1, targets[:,k+1:stop,None]).squeeze(-1)
                valid = torch.arange(k+1, stop, device=self.device)[None,:] < counts[:,None]
                sums = sums + token_lp.masked_fill(~valid, 0).sum(-1)
                del lp, out
        return (sums/counts).tolist()

    @torch.inference_mode()
    def propose(self, prompt, n, limit, seed):
        if not prompt.strip() or limit < 1 or not 1 <= n <= 8:
            raise ValueError("Provide a prompt and 1 to 8 proposals")
        prefix = self.prefix(prompt)
        if len(prefix)+limit > self.max_context:
            raise ValueError("Prompt plus requested generation exceeds context")
        torch.manual_seed(seed)
        x = torch.tensor([prefix], device=self.device)
        stop = self.model.generation_config.eos_token_id
        stop = set(stop if isinstance(stop, list) else [stop])
        stop.add(self.tokenizer.eos_token_id)
        answers, finished = [], []
        for count, options in [(1, dict(do_sample=False)),
                               (n-1, dict(do_sample=True, temperature=.7, top_p=.9))]:
            if count == 0:
                continue
            output = self.model.generate(
                input_ids=x, attention_mask=torch.ones_like(x), use_cache=True,
                max_new_tokens=limit, num_return_sequences=count,
                pad_token_id=self.tokenizer.eos_token_id, **options)
            for row in output[:,len(prefix):].tolist():
                end = next((i for i, t in enumerate(row) if t in stop), len(row))
                text = self.tokenizer.decode(row[:end], skip_special_tokens=True).strip()
                if text and text not in answers:
                    answers.append(text)
                    finished.append(end < len(row))
        if not answers:
            raise ValueError("No nonempty Qwen proposal")
        if any(finished):
            answers = [s for s, done in zip(answers, finished) if done]
        return answers, "eos" if any(finished) else "length"
