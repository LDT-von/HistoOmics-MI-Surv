"""One prespecified alternative to fixed secondary training views for Four CLS."""
import os
from pathlib import Path
from unittest.mock import patch

from scripts import noon234 as n
import numpy as np
import torch


def secondary_order(count):
    """Bag zero is the fixed anchor. Start with exactly the previous alternate."""
    if count < 1 or count > 16:
        raise ValueError("Unexpected number of interleaved bags")
    mid = count // 2
    return list(range(mid, count)) + list(range(1, mid))


def fixed_reference(fold):
    value = os.environ.get("NOON_FIXED_DIR")
    if not value:
        return None
    root = Path(value)
    if not root.is_absolute():
        raise ValueError("Use an absolute path to the completed fixed-16 results")
    row, head = n.o.c.reference(root, fold)
    ssl = row["ssl"]
    if ("view_policy" in row or "coverage" in ssl or ssl["batch"] != n.BATCH
            or row["train"] != 304 or row["val"] != 76
            or ssl["steps"] != 19*ssl["epochs"] or not 20 <= ssl["selected_epoch"] <= ssl["epochs"] <= 100
            or row["offdiag_weight"] != n.o.WEIGHT
            or abs(row["references"]["r100"]["c"]-n.EXPECTED[fold]) > 1e-8):
        raise ValueError("Expected original fixed-16 experiment")
    tag = "last" if ssl["stop"] == "stable" else "best"
    path = root/f"fold{fold}"/f"encoder_{tag}.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return row, head, path


class Rotation:
    def __init__(self, sources, fixed=None):
        self.sources = sources
        self.fixed = fixed

    def prepare(self, cache, primary, alternate):
        if len(self.sources) != len(primary) or len(alternate) != len(primary):
            raise ValueError("Training rows are not aligned")
        self.bank = []
        self.counts = []
        self.available = 0
        base = n.m.base
        for i, src in enumerate(self.sources):
            ids = base.selection(src)
            order = secondary_order(len(ids))
            if (not torch.equal(base.rows(src, ids[0]), primary[i].x)
                    or not torch.equal(base.rows(src, ids[order[0]]), alternate[i].x)):
                raise ValueError("Primary or secondary source mismatch")
            if len(np.unique(ids)) != ids.size:
                raise ValueError("Patch reuse across interleaved bags")
            options = [cache.bags[1][i]]
            if len(order) > 1:
                # Read each additional row once in ascending order, then restore bag order.
                extra = ids[order[1:]].reshape(-1)
                sort = np.argsort(extra)
                x = base.rows(src, extra[sort])[np.argsort(sort)]
                x = x.reshape(len(order)-1, base.LENGTH, src.feature_dim).to(cache.device)
                options.extend(x.split(1))
                cache.cache_mib += x.numel()*x.element_size()/2**20
            self.bank.append(options)
            self.counts.append((len(ids), ids.shape[1]))
            self.available += int(src.n_patches)
        if all(len(group) == 1 for group in self.bank):
            raise ValueError("No training patient has a new secondary view")

    def views(self, epoch):
        if epoch < 1:
            raise ValueError("Expected a one-based epoch")
        return [group[(epoch-1) % len(group)] for group in self.bank]

    def coverage(self, epoch):
        """Distinct positions in precomputed patient features through the selected epoch."""
        fixed = sum(min(k, 2)*width for k, width in self.counts)
        changed = sum(k > 2 for k, _ in self.counts)
        used = sum(min(k, epoch+1)*width for k, width in self.counts)
        return dict(training_patients=len(self.counts), rotating_patients=changed,
                    available_rows=self.available, fixed_rows=fixed, selected_rows=used,
                    selected_epoch=epoch, extra_rows=used-fixed)

    def compare_fixed(self, heldout, encode, device, t, e, labels, score, risk, fold):
        """Only after candidate selection. Reuse its predictions and the same validation order."""
        row, head, path = self.fixed
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["epoch"] != row["ssl"]["selected_epoch"] or row["fold"] != fold:
            raise ValueError("Wrong fixed-16 checkpoint")
        model = n.m.base.FlexibleMIIB(**state["model_kwargs"])
        model.load_state_dict(state["model_state"])
        model.to(device).eval().requires_grad_(False)
        x = encode(model, heldout["bags"], heldout["rna"], heldout["settings"], device)
        control, risk0 = n.v.metrics(n.r.logits(x.numpy().astype(float), head), t, e, labels)
        if not all(np.isclose(control[k], row["scores"]["four"][k], rtol=0, atol=1e-6) for k in ("c","nll")):
            raise ValueError("Cannot reproduce fixed-16 reference")
        point, draws = n.v._fold_delta(dict(time=t, event=e, baseline=risk0, candidate=risk),
                                      2000, np.random.default_rng(n.v.SEED+fold))
        if not np.isclose(point, score["c"]-control["c"]):
            raise ValueError("Inconsistent paired fixed-16 difference")
        return control, np.nanquantile(draws, [.025, .975]).tolist()


def replay(task, folder, device, old):
    train = []
    load = n.m.base.load_stream_manifest

    def capture(manifest, mode, *, include_test):
        if train or include_test or mode != "single_view" or manifest != task[2]:
            raise RuntimeError("Only the original training and validation manifest is allowed")
        cohort = load(manifest, mode, include_test=False)
        train.extend(cohort["train"]["bags"])
        return cohort

    rotation = Rotation(train, fixed_reference(task[1]))
    with patch.object(n.m.base, "load_stream_manifest", capture):
        row = n.replay(task, folder, device, old, rotation=rotation)
    return dict(view_policy="fixed_primary_rotate_secondary_v1", **row)


if __name__ == "__main__":
    for current in n.m.FOLDS:
        n.reference(current)
        fixed_reference(current)
    n.m.main(replay, "rotate234")
