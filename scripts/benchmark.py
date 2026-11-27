import typer
import time
import torch
from pathlib import Path
from diffusion_from_scratch.config import (
    load_model_config_yaml,
    load_formulation_config_yaml,
)
from diffusion_from_scratch.utils import fetch_device
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.optim import AdamW


class MeasurePeak:
    def __init__(self, device: torch.device):
        self.device = device
        self.peaks: list[float] = []
        self.baseline: float = 0.0
        self.t0: float = 0.0

    def __enter__(self) -> "MeasurePeak":
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        elif self.device.type == "mps":
            torch.mps.empty_cache()
            torch.mps.synchronize()
            self.baseline = torch.mps.current_allocated_memory()
        else:
            raise ValueError("Unsupported accelarator")
        self.t0 = time.perf_counter()
        return self

    def mark(self) -> None:
        if self.device.type == "cuda":
            self.peaks.append(torch.cuda.max_memory_allocated() / 1e9)
        elif self.device.type == "mps":
            self.peaks.append(torch.mps.current_allocated_memory() / 1e9)

    def __exit__(self, *args: object) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            dt = time.perf_counter() - self.t0
            peak = torch.cuda.max_memory_allocated() / 1e9
        elif self.device.type == "mps":
            torch.mps.synchronize()
            dt = time.perf_counter() - self.t0
            current = torch.mps.current_allocated_memory() / 1e9
            base = self.baseline / 1e9
            candidates = self.peaks + [current]
            peak = max(candidates) - base
        print(f"peak={peak:.2f}GB time={dt:.2f}s")


# estimate how much memory a certain model uses in training pass
def benchmark(
    model_config_path: Path = Path("configs/model/large_transformer.yaml"),
    formulation_config_path: Path = Path("configs/formulation/edm.yaml"),
    gray_scale: bool = False,
    batch_size: int = 16,
):
    device = fetch_device()
    # Measure peak of 1 training step
    with MeasurePeak(device) as m:
        # Load models / optimizer
        model_config = load_model_config_yaml(model_config_path)
        model = model_config.build().to(device)
        ema_model = AveragedModel(
            model=model,
            device=device,
            multi_avg_fn=get_ema_multi_avg_fn(decay=0.999),
        )
        ema_model.requires_grad_(False)
        formulation_config = load_formulation_config_yaml(formulation_config_path)
        loss_fn = formulation_config.build_loss()
        optimizer = AdamW(model.parameters(), lr=1e-4)

        # Synthetic dataset
        dataset_generator = torch.Generator(device=device).manual_seed(7)
        synth_image_batch = torch.randn(
            (batch_size, 1 if gray_scale else 3, 56, 56),
            generator=dataset_generator,
            device=device,
        )

        model.train()
        n_params = sum(p.numel() for p in model.parameters())
        n_buffers = sum(b.numel() for b in model.buffers())
        print(f"params={n_params} ({n_params / 1e6:.2f}M) buffers={n_buffers}")
        loss = loss_fn(images=synth_image_batch, model=model)
        m.mark()
        optimizer.zero_grad()
        loss.backward()
        m.mark()
        optimizer.step()
        ema_model.update_parameters(model)
        m.mark()


if __name__ == "__main__":
    typer.run(benchmark)
