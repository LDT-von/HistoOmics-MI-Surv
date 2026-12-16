"""Create an isolated module experiment from the protected v1 tag."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess

BASE = Path(__file__).resolve().parent
TAG = "histoomics-mi-surv-v1.0.0"
CODE = "670558b7d59d2b45efa55e727fae55371e31a93a"
NAME = "BLCA_5Fold_Shared4096_B16_E100_ValPeak5"
SHA = "170aee38a9533ea7cb5dd4cfe412e45ad098d8c96771d6680bae7d90373edd12"


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args],
                                   text=True, encoding="utf8").strip()


def create(slug, parent):
    if len(slug) > 40 or not re.fullmatch("[a-z][a-z0-9]*(?:-[a-z0-9]+)*", slug):
        raise ValueError("Use a short module name like rna-adapter")
    dest = Path(parent) / ("v1-" + slug)
    ref = git(BASE, "rev-parse", "refs/tags/" + TAG + "^{commit}")
    changes = set(git(BASE, "diff", "--name-only", CODE, ref).splitlines())
    if changes - {"AGENTS.md", "BASELINE_V1.md", "new_variant.py"}:
        raise RuntimeError("Unexpected baseline changes")
    dest.mkdir(parents=True, exist_ok=False)
    git(BASE, "clone", "--no-hardlinks", "--single-branch", "--branch", TAG,
        str(BASE), str(dest))
    git(dest, "remote", "remove", "origin")
    if git(dest, "rev-parse", "HEAD") != ref:
        raise RuntimeError("Unexpected checkout")
    package = dest / (NAME + ".pyz")
    if hashlib.sha256(package.read_bytes()).hexdigest() != SHA:
        raise RuntimeError("Unexpected baseline package")
    branch = "experiment/v1-" + slug
    git(dest, "switch", "-c", branch)
    entry = dest / "scripts/shared4096.py"
    source = entry.read_bytes()
    if source.count(NAME.encode()) != 1:
        raise RuntimeError("Check experiment name")
    new = NAME + "_" + slug
    entry.write_bytes(source.replace(NAME.encode(), new.encode()))
    with (dest / "VARIANT.md").open("x", encoding="utf8") as f:
        f.write(f"""# {new}

基线为 {TAG}，提交 {ref}。仅在本副本的 {branch} 分支开发，未连接远端。
已单独设置实验名，尚未添加模块。阅读 BASELINE_V1.md 定位代码。
记录模块、配置差异和验证结果，保留基线包。新输出目录为 /data1/decur_runs/{new}/。
如更改实验配置，同步更新实验名和本文。新增源码要纳入打包清单。

修改后在副本根目录执行

    python -X utf8 -B build_shared4096.py {new}.pyz
    python -X utf8 -I -B test_shared4096.py {new}.pyz

未获授权不启动真实训练或发布。
""")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slug")
    print(create(parser.parse_args().slug, BASE.parents[1] / "variants"))
