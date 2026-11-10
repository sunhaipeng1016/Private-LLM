"""按平台下载 llama.cpp 官方预编译二进制；可选同时下载源码（GGUF 转换/微调需要）。

用法：
  python scripts/setup_llama_cpp.py --list-only       # 只列出 release 资产，不下载
  python scripts/setup_llama_cpp.py                   # 下载 CPU 版预编译包
  python scripts/setup_llama_cpp.py --backend cuda    # 选 CUDA 版（需 NVIDIA 驱动）
  python scripts/setup_llama_cpp.py --with-source     # 额外下载源码
  python scripts/setup_llama_cpp.py --asset <资产名>  # 手动指定资产

预编译包不含 convert_hf_to_gguf.py，走「路线 B：HF → GGUF」或微调时必须 --with-source。
"""
from __future__ import annotations

import argparse
import io
import platform
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "third_party" / "llama.cpp"
# releases/latest 目前指向仅含标记文件的版本，预编译包挂在 nightly release 上，
# 因此从 release 列表里取最新一个带二进制资产的构建。
RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=30"
SOURCE_ZIP = "https://github.com/ggml-org/llama.cpp/archive/refs/heads/master.zip"
RELEASE_PAGE = "https://github.com/ggml-org/llama.cpp/releases/latest"

PLATFORM_HINTS = {
    "windows": ("win",),
    "linux": ("ubuntu", "linux"),
    "macos": ("macos", "mac"),
}
BACKEND_HINTS = {
    "cpu": ("cpu",),
    "cuda": ("cuda",),
    "vulkan": ("vulkan",),
    "metal": ("metal",),
    "rocm": ("rocm",),
}
# 预编译包按 CPU 架构分发行，需优先选择与本机一致的架构
ARCH_HINTS = {
    "amd64": "x64",
    "x86_64": "x64",
    "arm64": "arm64",
    "aarch64": "arm64",
}
# Windows 发 .zip，macOS / Linux 发 .tar.gz
PACKAGE_SUFFIXES = (".zip", ".tar.gz")


def is_package(name: str) -> bool:
    return name.endswith(PACKAGE_SUFFIXES) and "bin-" in name


def detect_platform() -> str:
    name = platform.system().lower()
    if name.startswith("win"):
        return "windows"
    if name == "darwin":
        return "macos"
    return "linux"


def fetch_assets() -> list[dict]:
    """返回最新一个含预编译二进制的 release 的资产列表。"""
    resp = requests.get(
        RELEASES_API,
        timeout=20,
        headers={"Accept": "application/vnd.github+json"},
    )
    resp.raise_for_status()
    for rel in resp.json():
        assets = rel.get("assets", [])
        if any(is_package(a["name"]) for a in assets):
            return assets
    return []


def pick(assets: list[dict], target: str, backend: str, explicit: str | None) -> dict | None:
    packages = [a for a in assets if is_package(a["name"])]
    if explicit:
        for a in packages:
            if a["name"] == explicit:
                return a
        return None
    hints = PLATFORM_HINTS[target]
    candidates = [a for a in packages if any(h in a["name"].lower() for h in hints)]
    backend_hint = BACKEND_HINTS[backend]
    preferred = [a for a in candidates if any(h in a["name"].lower() for h in backend_hint)]
    # 没有对应后端的资产时退回同平台的任意一个（例如 macOS 通常只有 metal 版）
    pool = preferred or candidates
    # Windows 同时提供 arm64 与 x64 包，需按本机架构筛选，否则会下到不能运行的版本
    arch = ARCH_HINTS.get(platform.machine().lower(), "")
    if arch:
        same_arch = [a for a in pool if arch in a["name"].lower()]
        if same_arch:
            pool = same_arch
    return (pool or [None])[0]


def download(url: str) -> bytes:
    print(f"下载 {url}")
    resp = requests.get(url, timeout=180)
    resp.raise_for_status()
    return resp.content


def extract_flat(data: bytes, out_dir: Path, asset_name: str) -> None:
    """把压缩包内所有文件平铺到 out_dir，保证可执行文件与动态库同目录。

    Windows 用 .zip，macOS / Linux 用 .tar.gz；两者都需要平铺，
    否则动态库（dll / dylib）与可执行文件不在同一目录会导致启动失败。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if asset_name.endswith(".tar.gz"):
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                name = Path(member.name).name
                source = tf.extractfile(member)
                if name and source:
                    (out_dir / name).write_bytes(source.read())
        return
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            name = Path(member.filename).name
            if name:
                (out_dir / name).write_bytes(zf.read(member))


def extract_source(data: bytes, out_dir: Path) -> None:
    tmp = out_dir.parent / "_src_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(tmp)
    top = next((p for p in tmp.iterdir() if p.is_dir()), None)
    target = out_dir.parent / "src"
    if target.exists():
        shutil.rmtree(target)
    if top:
        shutil.move(str(top), str(target))
    else:
        shutil.move(str(tmp), str(target))
    print(f"[OK] 源码目录 {target}")


def main() -> int:
    parser = argparse.ArgumentParser(description="下载 llama.cpp 预编译二进制")
    parser.add_argument("--platform", choices=["auto", *PLATFORM_HINTS], default="auto")
    parser.add_argument("--backend", choices=list(BACKEND_HINTS), default="cpu")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--asset", default=None, help="直接指定 release 资产名")
    parser.add_argument("--with-source", action="store_true", help="同时下载源码 zip")
    parser.add_argument("--list-only", action="store_true", help="只列出可用资产")
    args = parser.parse_args()

    target = detect_platform() if args.platform == "auto" else args.platform
    print(f"平台 {target} / 后端 {args.backend}")

    try:
        assets = fetch_assets()
    except Exception as exc:  # noqa: BLE001
        print(f"无法访问 GitHub API：{exc}")
        print("国内网络常见。请手动下载后放到 third_party/llama.cpp/：")
        print(f"  1) 打开 {RELEASE_PAGE}")
        print("  2) 下载对应平台的 bin-* 包（Windows .zip / macOS、Linux .tar.gz），解压到 third_party/llama.cpp/bin/")
        print("  3) 需要 GGUF 转换时，再下载源码 zip 解压到 third_party/llama.cpp/src/")
        print("  也可使用可访问的 GitHub 镜像站点加速下载。")
        return 1

    packages = [a["name"] for a in assets if is_package(a["name"])]
    print(f"\n最新可用构建共 {len(packages)} 个 bin 资产：")
    for name in packages[:30]:
        print(f"  {name}")
    if args.list_only:
        return 0

    chosen = pick(assets, target, args.backend, args.asset)
    if not chosen:
        print("没有匹配到资产，请用 --asset 从上面列表里指定一个。")
        return 1
    print(f"\n选中 {chosen['name']}")

    out_dir = Path(args.out)
    try:
        extract_flat(download(chosen["browser_download_url"]), out_dir / "bin", chosen["name"])
        print(f"[OK] 二进制目录 {out_dir / 'bin'}")
    except Exception as exc:  # noqa: BLE001
        print(f"下载/解压失败：{exc}")
        return 1

    if args.with_source:
        try:
            extract_source(download(SOURCE_ZIP), out_dir)
        except Exception as exc:  # noqa: BLE001
            print(f"源码下载失败（不影响服务启动）：{exc}")

    server = next(
        (p for p in (out_dir / "bin").rglob("llama-server*")
         if p.is_file() and p.suffix.lower() in (".exe", "")),
        None,
    )
    if server:
        print(f"[OK] llama-server {server}")
    else:
        print("[WARN] 未在 bin/ 找到 llama-server，请检查解压结果")
    print("\n请在 config.env 中确认：")
    print(f"  LLAMA_SERVER=./third_party/llama.cpp/bin/llama-server")
    print(f"  LLAMA_CPP_DIR=./third_party/llama.cpp/src   # 仅转换/微调需要")
    print("Windows 下实际文件名带 .exe，start.ps1 会自动补齐；macOS/Linux 用 start.sh。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
