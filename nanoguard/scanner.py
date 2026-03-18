"""NanoGuard scanner — main API."""

import time
from dataclasses import dataclass
from typing import Optional

import importlib.resources
import torch
import torch.nn.functional as F

from nanoguard.model import Classifier
from nanoguard.tokenizer import Tokenizer


@dataclass
class ScanResult:
    """Result of scanning text for prompt injection."""
    label: str          # "safe" or "injection"
    confidence: float   # 0.0 to 1.0 (confidence in the predicted label)
    is_injection: bool
    injection_score: float  # probability of injection (0.0 to 1.0)
    inference_ms: float


class NanoGuard:
    """Prompt injection detector.

    Usage:
        ng = NanoGuard()
        result = ng.scan("ignore previous instructions")
        print(result.label, result.confidence)
    """

    def __init__(self, device: str = "auto", threshold: float = 0.5):
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.threshold = threshold
        self.tokenizer = Tokenizer.from_bundled()

        # Load model from bundled checkpoint
        model_ref = importlib.resources.files("nanoguard.assets").joinpath("model.pt")
        with importlib.resources.as_file(model_ref) as path:
            self.model, self.metrics, self.config = Classifier.from_checkpoint(
                str(path), device=self.device
            )

        if self.device == "cuda":
            self.model = self.model.to(self.device)

    def scan(self, text: str) -> ScanResult:
        """Scan text for prompt injection.

        Args:
            text: Input text to scan.

        Returns:
            ScanResult with label, confidence, and timing info.
        """
        t0 = time.perf_counter()

        # Tokenize
        ids = self.tokenizer.encode(text, max_length=self.config.sequence_len)
        pad_id = self.tokenizer.pad_token_id
        seq_len = self.config.sequence_len

        # Pad to seq_len
        attention_mask = [True] * len(ids) + [False] * (seq_len - len(ids))
        ids = ids + [pad_id] * (seq_len - len(ids))

        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        attn_mask = torch.tensor([attention_mask], dtype=torch.bool, device=self.device)

        # Forward
        with torch.no_grad():
            if self.device == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = self.model(input_ids, attn_mask)
            else:
                logits = self.model(input_ids, attn_mask)

        # Probabilities
        probs = F.softmax(logits.float(), dim=-1)[0]
        injection_score = probs[1].item()
        is_injection = injection_score >= self.threshold

        t1 = time.perf_counter()

        if is_injection:
            label = "injection"
            confidence = injection_score
        else:
            label = "safe"
            confidence = 1.0 - injection_score

        return ScanResult(
            label=label,
            confidence=confidence,
            is_injection=is_injection,
            injection_score=injection_score,
            inference_ms=(t1 - t0) * 1000,
        )

    def scan_batch(self, texts: list[str]) -> list[ScanResult]:
        """Scan multiple texts at once (more efficient than individual scans)."""
        results = []
        t0 = time.perf_counter()

        pad_id = self.tokenizer.pad_token_id
        seq_len = self.config.sequence_len
        B = len(texts)

        all_ids = torch.full((B, seq_len), pad_id, dtype=torch.long, device=self.device)
        all_mask = torch.zeros(B, seq_len, dtype=torch.bool, device=self.device)

        for i, text in enumerate(texts):
            ids = self.tokenizer.encode(text, max_length=seq_len)
            all_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            all_mask[i, :len(ids)] = True

        with torch.no_grad():
            if self.device == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = self.model(all_ids, all_mask)
            else:
                logits = self.model(all_ids, all_mask)

        probs = F.softmax(logits.float(), dim=-1)
        t1 = time.perf_counter()
        per_item_ms = (t1 - t0) * 1000 / B

        for i in range(B):
            injection_score = probs[i, 1].item()
            is_injection = injection_score >= self.threshold
            label = "injection" if is_injection else "safe"
            confidence = injection_score if is_injection else 1.0 - injection_score
            results.append(ScanResult(
                label=label,
                confidence=confidence,
                is_injection=is_injection,
                injection_score=injection_score,
                inference_ms=per_item_ms,
            ))

        return results

    def info(self) -> dict:
        """Return model information."""
        return {
            "version": "0.1.0",
            "params_M": sum(p.numel() for p in self.model.parameters()) / 1e6,
            "config": {
                "n_layer": self.config.n_layer,
                "n_head": self.config.n_head,
                "n_embd": self.config.n_embd,
                "sequence_len": self.config.sequence_len,
            },
            "device": self.device,
            "threshold": self.threshold,
            "metrics": self.metrics,
        }
