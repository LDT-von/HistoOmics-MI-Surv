"""Build only the isolated Synergy Transfer zipapp, using the v1 source manifest."""
import hashlib
import io
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from scripts import shared4096 as app

V1 = "BLCA_5Fold_Shared4096_B16_E100_ValPeak5"
V1_SHA = "170aee38a9533ea7cb5dd4cfe412e45ad098d8c96771d6680bae7d90373edd12"
ADDED = "scripts/synergy_transfer.py"
EDITED = {"scripts/shared4096.py", "scripts/region_views.py", "comparison_miib.py"}


def build(output):
    root = Path(__file__).resolve().parent
    output = Path(output).resolve()
    if app.NAME != V1 + "_synergy-transfer" or output.name != app.NAME + ".pyz" or not output.is_relative_to(root):
        raise ValueError("Use the variant filename inside its own repository")
    baseline = root / (V1 + ".pyz")
    if app.base.digest(baseline) != V1_SHA:
        raise ValueError("Unexpected v1 source manifest")
    if Path(app.transfer.__file__).resolve() != root / ADDED:
        raise ValueError("Expected the local Synergy Transfer module")
    payload = io.BytesIO()
    with ZipFile(baseline) as old, ZipFile(payload, "w") as new:
        for name in sorted(set(old.namelist()) | {ADDED}):
            path = root / name
            if name == "__main__.py" or (name.endswith("/__init__.py") and not path.exists()):
                data = old.read(name)
            else:
                data = path.read_text(encoding="utf-8-sig").encode()
            if name not in EDITED | {ADDED} and data != old.read(name):
                raise ValueError(f"Unexpected change outside the module: {name}")
            new.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    digest = hashlib.sha256(payload.getvalue()).hexdigest()
    if not output.exists() or app.base.digest(output) != digest:
        with NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
            tmp.write(payload.getvalue())
        Path(tmp.name).replace(output)
    print(output, digest, ADDED)
    return digest


if __name__ == "__main__":
    build(Path(sys.argv[1]))
