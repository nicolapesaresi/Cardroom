"""Ring buffer of decisions kept on the training device (unified memory on Apple
silicon), observations stored in half precision: every feature is a small
fraction, so f16 is exact enough and halves the 8 KB/decision of f32."""
import numpy as np
import torch

from cardroom import briscola as br


class Replay:
    def __init__(self, capacity: int, device: torch.device, obs_dtype: torch.dtype = torch.float16):
        self.capacity = capacity
        self.device = device
        self.obs = torch.zeros((capacity, br.OBS_SIZE), dtype=obs_dtype, device=device)
        self.legal = torch.zeros((capacity, br.N_CARDS), dtype=torch.bool, device=device)
        self.action = torch.zeros(capacity, dtype=torch.int64, device=device)
        self.outcome = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.margin = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.size = 0
        self.pos = 0
        self.added = 0

    def add(self, samples: dict[str, np.ndarray]) -> int:
        n = len(samples["action"])
        if n == 0:
            return 0
        if n > self.capacity:  # keep the newest
            samples = {k: v[-self.capacity :] for k, v in samples.items()}
            n = self.capacity
        cols = {
            "obs": torch.from_numpy(samples["obs"]),
            "legal": torch.from_numpy(samples["legal"]),
            "action": torch.from_numpy(samples["action"].astype(np.int64)),
            "outcome": torch.from_numpy(samples["outcome"].astype(np.float32)),
            "margin": torch.from_numpy(samples["margin"].astype(np.float32)),
        }
        first = min(n, self.capacity - self.pos)
        for name, src in cols.items():
            dst = getattr(self, name)
            dst[self.pos : self.pos + first] = src[:first].to(self.device, dst.dtype)
            if first < n:
                dst[: n - first] = src[first:].to(self.device, dst.dtype)
        self.pos = (self.pos + n) % self.capacity
        self.size = min(self.size + n, self.capacity)
        self.added += n
        return n

    def sample(self, batch: int, generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
        idx = torch.randint(self.size, (batch,), device=self.device, generator=generator)
        return {
            "obs": self.obs[idx].float(),
            "legal": self.legal[idx],
            "action": self.action[idx],
            "outcome": self.outcome[idx],
            "margin": self.margin[idx],
        }
