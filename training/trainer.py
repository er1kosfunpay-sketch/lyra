import math
import time
import torch
from pathlib import Path
from .checkpoint import save_checkpoint

def run_training(model, train_loader, val_loader, optimizer, scheduler, device,
                 steps, accum=1, checkpoint_dir="checkpoints", resume_step=0,
                 save_every=500, amp=True, log_every=25, scaler=None,
                 checkpoint_extra=None):
    if steps < 0 or resume_step < 0 or resume_step > steps:
        raise ValueError("steps and resume_step must satisfy 0 <= resume_step <= steps")
    if accum <= 0 or save_every <= 0 or log_every <= 0:
        raise ValueError("accum, save_every and log_every must be positive")
    if len(train_loader) == 0:
        raise ValueError("training loader is empty")

    model.to(device)
    use_amp = amp and device.type == "cuda"
    bf16 = use_amp and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    if scaler is None:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp and not bf16)

    model.train()
    iterator = iter(train_loader)
    tokens_processed = resume_step * accum * (train_loader.batch_size or 1) * getattr(train_loader.dataset, "seq_len", 0)
    window_tokens = 0
    window_started = time.perf_counter()

    for step in range(resume_step, steps):
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for _ in range(accum):
            try:
                x, y = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                try:
                    x, y = next(iterator)
                except StopIteration as exc:
                    raise ValueError("training loader produced no batches") from exc
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                loss = model(x, labels=y)["loss"]
            if loss is None or not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step + 1}")
            scaler.scale(loss / accum).backward()
            running_loss += loss.detach().item() / accum
            batch_tokens = x.numel()
            tokens_processed += batch_tokens
            window_tokens += batch_tokens

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()

        if (step + 1) % log_every == 0 or step + 1 == steps:
            was_training = model.training
            model.eval()
            vals = []
            try:
                with torch.no_grad():
                    for j, (vx, vy) in enumerate(val_loader):
                        if j >= 10:
                            break
                        with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                            val_loss = model(vx.to(device), labels=vy.to(device))["loss"]
                        if val_loss is not None and torch.isfinite(val_loss):
                            vals.append(val_loss.item())
            finally:
                model.train(was_training)

            val_mean = sum(vals) / len(vals) if vals else math.nan
            perplexity = math.exp(min(val_mean, 20)) if math.isfinite(val_mean) else math.nan
            elapsed = max(time.perf_counter() - window_started, 1e-9)
            tok_per_second = window_tokens / elapsed
            vram = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
            print(f"step={step + 1}/{steps} train_loss={running_loss:.4f} "
                  f"val_loss={val_mean:.4f} ppl={perplexity:.2f} "
                  f"grad_norm={float(grad_norm):.3f} tokens_seen={tokens_processed} "
                  f"tok/s={tok_per_second:.0f} vram_gb={vram:.2f}", flush=True)
            window_tokens = 0
            window_started = time.perf_counter()

        if (step + 1) % save_every == 0 or step + 1 == steps:
            save_checkpoint(Path(checkpoint_dir) / "latest.pt", model, optimizer,
                            scheduler, step + 1, scaler,
                            extra={"phase": "training", **(checkpoint_extra or {})})
    return scaler
