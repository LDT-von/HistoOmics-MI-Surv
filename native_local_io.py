"""Keep local refreshes independent of Windows locks on open display files."""
from pathlib import Path
from tempfile import NamedTemporaryFile
import sys
import time


def alternate(path):
    return path.with_name(path.stem + '.latest' + path.suffix)


def current(path):
    other = alternate(path)
    if other.is_file() and (not path.is_file() or other.stat().st_mtime_ns > path.stat().st_mtime_ns):
        return other
    return path


def publish_local(path, payload, *, refresh=False):
    """Write a derived local report, preserving the previous generation on failure."""
    if not refresh and path.is_file() and current(path) == path:
        try:
            if path.read_bytes() == payload:
                return path
        except PermissionError:
            pass
    with NamedTemporaryFile(dir=path.parent, prefix=path.stem + '-', suffix='.tmp', delete=False) as f:
        f.write(payload)
    stage = Path(f.name)
    for dest in (path, alternate(path)):
        for delay in (0, .15, .4, 1.0, 2.0):
            if delay:
                time.sleep(delay)
            try:
                stage.replace(dest)
            except PermissionError:
                continue
            if dest != path:
                print('Local view locked, using', dest.name, file=sys.stderr, flush=True)
            return dest
    raise PermissionError(f'Local view and its alternate are locked: {path.name}, staging {stage.name}')
