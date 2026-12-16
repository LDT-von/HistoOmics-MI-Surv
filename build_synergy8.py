"""Assemble the standalone Fold 1/3 E50 runner without overwriting any historical package."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "BLCA_5Fold_Shared4096_B16_E100_ValPeak5_synergy-transfer.pyz"
PIN = "d5be1bfe183920b3097272bb08a1b951d87c35a16a8bf823e05f3676f431ff62"
NAME = "BLCA_Fold13_SynergyAblation8_B16_E50_ValEvery1"
EXTRA = ("scripts/synergy8.py", "scripts/synergy8_model.py", "scripts/synergy8_reports.py")


def build():
    output = ROOT/(NAME+".pyz")
    data = SOURCE.read_bytes()
    if sha256(data).hexdigest() != PIN:
        raise ValueError("Source package digest mismatch")
    buf = BytesIO()
    with ZipFile(BytesIO(data)) as old, ZipFile(buf, "w") as new:
        for key in sorted([*old.namelist(), *EXTRA]):
            if key == "__main__.py":
                content = b"from scripts.synergy8 import main\nmain()\n"
            elif key in EXTRA:
                content = (ROOT/key).read_text(encoding="utf-8-sig").encode()
            else:
                content = old.read(key)
                if (ROOT/key).is_file() and (ROOT/key).read_text(encoding="utf-8-sig").encode() != content:
                    raise ValueError(f"Unexpected changes to {key}")
            new.writestr(ZipInfo(key), content, compress_type=ZIP_DEFLATED)
    with NamedTemporaryFile(dir=ROOT, delete=False) as tmp:
        tmp.write(buf.getvalue())
    Path(tmp.name).replace(output)
    print(sha256(buf.getvalue()).hexdigest(), output.name)


if __name__ == "__main__":
    build()
