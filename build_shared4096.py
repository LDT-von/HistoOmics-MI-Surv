"""Build a deterministic, source-only zipapp using the experiment's local imports."""
import sys
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from scripts import shared4096 as app


def build(output, entry="scripts.shared4096"):
    root = Path(__file__).resolve().parent
    sources = set()
    for mod in tuple(sys.modules.values()):
        path = getattr(mod, "__file__", None)
        if not path or not Path(path).is_absolute():
            continue
        path = Path(path).resolve()
        if path.is_relative_to(root) and path.suffix == ".py" and path != Path(__file__).resolve():
            rel = path.relative_to(root).as_posix()
            if "/" in rel and not rel.startswith(("scripts/", "uni_views/")):
                raise ValueError(rel)
            sources.add(rel)
    with ZipFile(output, "w") as z:
        def add(name, data):
            z.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)

        add("__main__.py", f"from {entry} import main\nmain()\n")
        for d in ("scripts", "uni_views"):
            if f"{d}/__init__.py" not in sources:
                add(f"{d}/__init__.py", "")
        for name in sorted(sources):
            add(name, (root/name).read_text(encoding="utf-8-sig"))
    print(output, app.base.digest(output), sorted(sources))


if __name__ == "__main__":
    if sys.argv[1:] == ["--server"]:
        import server_fold1

        build(Path(__file__).with_name(server_fold1.NAME + ".pyz"), "server_fold1")
    elif sys.argv[1:] == ["--single-c"]:
        import pilot

        build(Path(__file__).with_name(pilot.NAME + ".pyz"), "pilot")
    else:
        build(Path(sys.argv[1]))
