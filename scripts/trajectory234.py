"""Sparse matched MIIB replay with training-only checkpoint choice."""
import time
from unittest.mock import patch

import numpy as np
import torch
from scripts import fold234 as m

v = m.v
base = m.base


def rank_epoch(x, t, e, y):
    splits = m.StratifiedKFold(4, shuffle=True, random_state=13).split(x, e)
    scores = [m.fit(x, t, e, y, a, b, (1, 1, 1, 1), 4)[0] for a, b in splits]
    return dict(c=float(np.average([s["c"] for s in scores], weights=[s["pairs"] for s in scores])),
                nll=float(np.mean([s["nll"] for s in scores])))


def train(primary, alternate, rna, device, folder, limit, fold, target):
    epochs = range(20, limit + 1, 20)

    class Monitor(v.convergence.Monitor):
        def representations(self, model, device):
            diagnostics = super().representations(model, device)
            epoch = len(self.losses) + 1
            if epoch in epochs:
                torch.save(model.state_dict(), folder / f"epoch{epoch}.pt")
            return diagnostics

        def update(self, loss, diagnostics):
            row = super().update(loss, diagnostics)
            row["v2_stable"] = row["stable"]
            row["stable"] = False
            return row

    with patch.object(v.convergence, "Monitor", Monitor):
        model, info = original_train(primary, alternate, rna, device, folder, limit)
    t, e, y = target
    candidates = []
    for epoch in epochs:
        start = time.monotonic()
        model.load_state_dict(torch.load(folder / f"epoch{epoch}.pt", map_location="cpu", weights_only=True))
        x = v.miib.encode_probe_features(model, primary, rna, dict(patch_chunk_size=base.LENGTH), device)
        score = rank_epoch(x.numpy().astype(float), t, e, y)
        candidates.append(dict(epoch=epoch, **score))
        v.record(folder, stage="inner_epoch", fold=fold, epoch=epoch, seconds=time.monotonic()-start, **score)
    chosen = min(candidates, key=lambda r: (-r["c"], r["nll"]))["epoch"]
    base.publish(folder / "epochs.json", dict(selected=chosen, candidates=candidates))
    model.load_state_dict(torch.load(folder / f"epoch{chosen}.pt", map_location="cpu", weights_only=True))
    info.update(selected_epoch=chosen, stop="fixed_budget", selection="train_cv_four")
    return model, info


original_train = v.train_encoder
original_reference = base.read_reference


def replay(task, folder, device, old):
    _, fold, manifest, reference, report = task
    target = []

    def read(*args):
        ref = original_reference(*args)
        t, e = ref["train"]
        target.extend([t, e, base.discretize_labels(t, base.checked_edges(t, e, report))])
        return ref

    with patch.object(base, "read_reference", read), patch.object(
        v, "train_encoder", lambda *a: train(*a, fold, target)
    ), patch.object(v, "compare", lambda *a: m.evaluate(*a, old, verify=False)):
        return v.run_fold(manifest, reference, report, fold, device, folder, 120 if fold == 2 else 100)


if __name__ == "__main__":
    m.main(replay, "trajectory234")
