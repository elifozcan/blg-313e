import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader


def make_loader(ds, tcfg, shuffle):
    return DataLoader(ds, batch_size=tcfg["batch_size"], shuffle=shuffle, drop_last=shuffle,
                      num_workers=tcfg["num_workers"], persistent_workers=tcfg["num_workers"] > 0)


def fit(model, step_fn, train_loader, val_loader, tcfg, device, out_dir, params=None):
    """step_fn(batch, train) -> (loss, logs). En iyi val kaybını best.pt olarak kaydeder."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.to(device)
    opt = torch.optim.AdamW(params if params is not None else model.parameters(), lr=tcfg["lr"], weight_decay=1e-5)
    epochs = tcfg["epochs"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    cap = tcfg.get("max_steps_per_epoch")
    best = float("inf")
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for i, batch in enumerate(train_loader):
            if cap and i >= cap:
                break
            loss, _ = step_fn(batch, True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot, n = tot + loss.item(), n + 1
        sched.step()

        model.eval()
        vt, vn = 0.0, 0
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                if cap and i >= cap:
                    break
                loss, _ = step_fn(batch, False)
                vt, vn = vt + loss.item(), vn + 1
        val = vt / max(vn, 1)
        print(f"epoch {ep:03d}/{epochs} train {tot / max(n, 1):.4f} val {val:.4f} ({time.time() - t0:.0f}s)")
        torch.save(model.state_dict(), out / "last.pt")
        if val < best:
            best = val
            torch.save(model.state_dict(), out / "best.pt")
    print(f"best val {best:.4f} -> {out / 'best.pt'}")
