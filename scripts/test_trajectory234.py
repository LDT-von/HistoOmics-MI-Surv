from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from scripts.trajectory234 import train, v, torch, np


def test_sparse():
    class Tiny(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

    def batch(model, *args):
        loss = model.weight.square().sum()
        return loss, dict(miib=loss.detach(), geometry=loss.detach()*0)

    def encode(model, bags, rna, *args):
        return rna * model.weight.detach()

    rng = np.random.default_rng(13)
    n = 80
    bags = [SimpleNamespace(feature_dim=4)] * n
    rna = torch.tensor(rng.normal(size=(n, 16)))
    t = rng.uniform(0, 4, n)
    target = t, rng.binomial(1, .5, n).astype(float), t.astype(int)
    with tempfile.TemporaryDirectory() as tmp, patch.object(v.base, "FlexibleMIIB", Tiny), patch.object(
        v, "ssl_batch", batch
    ), patch.object(v.miib, "encode_probe_features", encode), v.threadpool_limits(1):
        folder = Path(tmp)
        model, info = train(bags, bags, rna, torch.device("cpu"), folder, 40, 2, target)
        assert info["selected_epoch"] in (20, 40)
        assert len(list(folder.glob("epoch*.pt"))) == 2
        assert not model.training and not model.weight.requires_grad


if __name__ == "__main__":
    test_sparse()
