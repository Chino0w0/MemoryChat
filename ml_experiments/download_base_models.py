from __future__ import annotations

"""
Reproducible Base Small-Model Downloader & Verifier for MemoryChat (Plan A).

Downloads and verifies the two open-source Chinese base small models required by
MemoryChat's small-large model collaboration architecture:

  1. Classification Base Model (`hfl/rbt3` -> `models/rbt3/`):
     - 3-layer Chinese RoBERTa-wwm-ext tiny encoder (~38.48M params, hidden_size=768)
     - Used to fine-tune `MemoryGate-RBT3` (3-class memory-worthiness gate: skip / profile / episodic)

  2. Semantic Retrieval Base Model (`BAAI/bge-small-zh-v1.5` -> `models/bge-small-zh-v1.5/`):
     - 4-layer Chinese dense bi-encoder (~23.96M params, hidden_size=512)
     - Used for millisecond-level Top-K personal memory vector retrieval

Network Resilience:
  Streams files via `httpx` with automatic mirror fallback across:
    1) HuggingFace official (`https://huggingface.co/{repo_id}/resolve/main/{path}`)
    2) HF-Mirror mainland relay (`https://hf-mirror.com/{repo_id}/resolve/main/{path}`)
    3) ModelScope domestic mirror (`https://www.modelscope.cn/models/{repo_id}/resolve/master/{path}`)

Integrity Guarantee:
  Verifies exact byte size AND SHA-256 digest of every downloaded file and writes
  `models/MANIFEST.json` with architecture specifications and file checksums.
"""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
CANONICAL_HOST_MODELS_DIR = Path(r"e:\AgentProject\MemoryChat\models")


@dataclass(frozen=True)
class FileSpec:
    rel_path: str
    expected_bytes: int
    expected_sha256: str


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo_id: str
    local_subdir: str
    role: str
    license_name: str
    source_urls: tuple[str, ...]
    files: tuple[FileSpec, ...]


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="rbt3",
        repo_id="hfl/rbt3",
        local_subdir="rbt3",
        role="Plan A Small Model #1 Base: 3-class MemoryGate fine-tuning backbone (skip / profile / episodic)",
        license_name="Apache-2.0",
        source_urls=(
            "https://huggingface.co/hfl/rbt3",
            "https://hf-mirror.com/hfl/rbt3",
            "https://www.modelscope.cn/models/hfl/rbt3",
        ),
        files=(
            FileSpec("config.json", 828, "e27980144e165b5842a6cebd327d0cbf197e5ea26ebe27a85352d0c02d02f406"),
            FileSpec("tokenizer_config.json", 19, "61785aeaba176fba6d6489f27dccfd2ddee6aee2af0e590451cab7d8b57e0874"),
            FileSpec("vocab.txt", 109540, "45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c"),
            FileSpec("tokenizer.json", 268961, "53ff61207898738bbdc000f38abebef01041c8d23b6270c11855fc692d0a3ad6"),
            FileSpec("special_tokens_map.json", 112, "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3"),
            FileSpec("added_tokens.json", 2, "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"),
            FileSpec("README.md", 2091, "6883298edbf066053d51effe74dcea29f1911d5ddd68d0dc63e3cd7bbe699bd7"),
            FileSpec("pytorch_model.bin", 156380647, "3e04f7477f55dffce2a2fbc4d0ba35068415162a9e92e3d5cc74a49781ba4eb0"),
        ),
    ),
    ModelSpec(
        key="bge-small-zh-v1.5",
        repo_id="BAAI/bge-small-zh-v1.5",
        local_subdir="bge-small-zh-v1.5",
        role="Plan A Small Model #2 Base: 512-d Chinese dense semantic embedding model for Top-K memory retrieval",
        license_name="MIT",
        source_urls=(
            "https://huggingface.co/BAAI/bge-small-zh-v1.5",
            "https://hf-mirror.com/BAAI/bge-small-zh-v1.5",
            "https://www.modelscope.cn/models/BAAI/bge-small-zh-v1.5",
        ),
        files=(
            FileSpec("config.json", 776, "3853a7979202c348751b753e36f579c41d8da7d36af617d3d907e1fc9b441f2a"),
            FileSpec("tokenizer_config.json", 367, "e6f3b96db926a37d4039995fbf5ad17de158dfb8f6343d607e4dbaad18d75f5a"),
            FileSpec("vocab.txt", 109540, "45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c"),
            FileSpec("tokenizer.json", 439125, "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26"),
            FileSpec("special_tokens_map.json", 125, "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3"),
            FileSpec("1_Pooling/config.json", 190, "aaa8861589f80c961a03cc86c7eeaef7605c1676b9ab55329d33a304738769c6"),
            FileSpec("modules.json", 349, "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf"),
            FileSpec("sentence_bert_config.json", 52, "84e39fda68ccbff05bfa723ae9c0e70e23e2ec373b76e0f8c6e71af72a693cbf"),
            FileSpec("config_sentence_transformers.json", 124, "940d5f50db195fa6e5e6a4f122c095f77880de259d74b14a65779ed48bdd7c56"),
            FileSpec("README.md", 27670, "c48a4eeea77f6b1d38b48ec1c5b8d4f86d5550cc43fa345a0db1b2ca1d082369"),
            FileSpec("model.safetensors", 95827648, "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026"),
            FileSpec("pytorch_model.bin", 95842633, "7c5fe667bbed05dc10e246e229b701ad266fe4d95ab946e9e5aa402056611b88"),
        ),
    ),
)

MIRROR_TEMPLATES: dict[str, str] = {
    "huggingface": "https://huggingface.co/{repo_id}/resolve/main/{rel_path}",
    "hf-mirror": "https://hf-mirror.com/{repo_id}/resolve/main/{rel_path}",
    "modelscope": "https://www.modelscope.cn/models/{repo_id}/resolve/master/{rel_path}",
}


def compute_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def select_mirror_order(preferred: str = "auto") -> list[str]:
    """Probes mirror reachability with a short timeout so mainland networks do not stall."""
    if preferred in MIRROR_TEMPLATES:
        rest = [m for m in ("huggingface", "hf-mirror", "modelscope") if m != preferred]
        return [preferred, *rest]

    candidates = ["huggingface", "hf-mirror", "modelscope"]
    scored: list[tuple[float, str]] = []
    probe_timeout = httpx.Timeout(2.5, connect=2.0)
    for name in candidates:
        probe_url = MIRROR_TEMPLATES[name].format(repo_id="hfl/rbt3", rel_path="config.json")
        t0 = time.perf_counter()
        try:
            resp = httpx.get(probe_url, timeout=probe_timeout, follow_redirects=True)
            if resp.status_code == 200 and len(resp.content) > 100:
                scored.append((time.perf_counter() - t0, name))
                continue
        except Exception:
            pass
        scored.append((999.0, name))

    scored.sort(key=lambda item: item[0])
    ordered = [name for _, name in scored]
    print(f"[Mirror Probe] Fastest mirror order: {' -> '.join(ordered)}")
    return ordered


def download_file_with_fallback(
    repo_id: str,
    spec: FileSpec,
    dest_path: Path,
    mirror_order: list[str],
    force: bool = False,
) -> tuple[str, str]:
    """Streams a single file, verifies byte length and SHA-256, and returns (sha256, used_url)."""
    if not force and dest_path.exists() and dest_path.stat().st_size == spec.expected_bytes:
        existing_sha = compute_sha256(dest_path)
        if existing_sha == spec.expected_sha256:
            print(f"  [cached] {spec.rel_path} ({spec.expected_bytes:,} B, sha256={existing_sha[:12]}...)")
            return existing_sha, "local_cache"

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    timeout = httpx.Timeout(180.0, connect=8.0, read=60.0)
    errors: list[str] = []

    for mirror_name in mirror_order:
        url = MIRROR_TEMPLATES[mirror_name].format(repo_id=repo_id, rel_path=spec.rel_path)
        try:
            hasher = hashlib.sha256()
            written = 0
            t0 = time.perf_counter()
            with httpx.stream("GET", url, timeout=timeout, follow_redirects=True) as resp:
                resp.raise_for_status()
                with tmp_path.open("wb") as fw:
                    for chunk in resp.iter_bytes(chunk_size=256 * 1024):
                        fw.write(chunk)
                        hasher.update(chunk)
                        written += len(chunk)

            digest = hasher.hexdigest()
            if written != spec.expected_bytes:
                raise ValueError(f"size mismatch: got {written}, expected {spec.expected_bytes}")
            if digest != spec.expected_sha256:
                raise ValueError(f"sha256 mismatch: got {digest}, expected {spec.expected_sha256}")

            tmp_path.replace(dest_path)
            elapsed = max(0.001, time.perf_counter() - t0)
            mb_s = (written / (1024 * 1024)) / elapsed
            print(
                f"  [ok:{mirror_name}] {spec.rel_path} ({written:,} B, {mb_s:.1f} MB/s, sha256={digest[:12]}...)"
            )
            return digest, url
        except Exception as exc:
            errors.append(f"{mirror_name} ({url}): {type(exc).__name__}: {exc}")
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    raise RuntimeError(f"Failed to download {repo_id}/{spec.rel_path} from all mirrors:\n  " + "\n  ".join(errors))


def inspect_exact_parameter_count(model_dir: Path) -> int | None:
    """Computes exact tensor parameter count from pytorch_model.bin if torch is available."""
    bin_path = model_dir / "pytorch_model.bin"
    if not bin_path.exists():
        return None
    try:
        import torch

        state = torch.load(bin_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict):
            return int(
                sum(
                    tensor.numel()
                    for key, tensor in state.items()
                    if hasattr(tensor, "numel") and not key.startswith("cls.")
                )
            )
    except Exception:
        return None
    return None


def extract_architecture_summary(model_dir: Path) -> dict[str, Any]:
    cfg_path = model_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    pooling_path = model_dir / "1_Pooling" / "config.json"
    pooling_cfg = json.loads(pooling_path.read_text(encoding="utf-8")) if pooling_path.exists() else None
    exact_encoder_params = inspect_exact_parameter_count(model_dir)

    summary: dict[str, Any] = {
        "model_type": cfg.get("model_type", "bert"),
        "architectures": cfg.get("architectures", []),
        "num_hidden_layers": cfg.get("num_hidden_layers"),
        "hidden_size": cfg.get("hidden_size"),
        "intermediate_size": cfg.get("intermediate_size"),
        "num_attention_heads": cfg.get("num_attention_heads"),
        "max_position_embeddings": cfg.get("max_position_embeddings"),
        "vocab_size": cfg.get("vocab_size"),
        "encoder_parameters": exact_encoder_params,
        "encoder_parameters_millions": round(exact_encoder_params / 1_000_000, 2) if exact_encoder_params else None,
    }
    if pooling_cfg is not None:
        summary["pooling"] = {
            "word_embedding_dimension": pooling_cfg.get("word_embedding_dimension"),
            "pooling_mode_cls_token": pooling_cfg.get("pooling_mode_cls_token"),
            "pooling_mode_mean_tokens": pooling_cfg.get("pooling_mode_mean_tokens"),
        }
    return summary


def resolve_default_models_dir() -> Path:
    if CANONICAL_HOST_MODELS_DIR.parent.exists():
        return CANONICAL_HOST_MODELS_DIR
    return ROOT / "models"


def download_all_models(models_dir: Path, preferred_mirror: str = "auto", force: bool = False) -> dict[str, Any]:
    models_dir.mkdir(parents=True, exist_ok=True)
    mirror_order = select_mirror_order(preferred_mirror)
    manifest_models: dict[str, Any] = {}

    for model in MODEL_SPECS:
        print(f"\n=== Preparing Base Small Model: {model.repo_id} -> {models_dir / model.local_subdir} ===")
        target_dir = models_dir / model.local_subdir
        file_records: list[dict[str, Any]] = []
        total_bytes = 0

        for fspec in model.files:
            dest = target_dir / fspec.rel_path
            sha256_hex, resolved_from = download_file_with_fallback(
                repo_id=model.repo_id,
                spec=fspec,
                dest_path=dest,
                mirror_order=mirror_order,
                force=force,
            )
            size_bytes = dest.stat().st_size
            total_bytes += size_bytes
            file_records.append(
                {
                    "path": fspec.rel_path,
                    "bytes": size_bytes,
                    "sha256": sha256_hex,
                    "resolved_from": resolved_from,
                }
            )

        arch = extract_architecture_summary(target_dir)
        manifest_models[model.key] = {
            "model_id": model.repo_id,
            "local_dir": model.local_subdir,
            "role": model.role,
            "license": model.license_name,
            "source_urls": list(model.source_urls),
            "architecture": arch,
            "total_bytes": total_bytes,
            "total_mb": round(total_bytes / (1024 * 1024), 2),
            "files": file_records,
        }

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "models_root": str(models_dir),
        "mirror_fallback_chain": [MIRROR_TEMPLATES[m] for m in mirror_order],
        "models": manifest_models,
    }
    manifest_path = models_dir / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[Manifest Written] {manifest_path}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and SHA256-verify MemoryChat Plan A base small models")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=resolve_default_models_dir(),
        help="Target directory for local base models (default: e:\\AgentProject\\MemoryChat\\models or ./models)",
    )
    parser.add_argument(
        "--mirror",
        choices=["auto", "huggingface", "hf-mirror", "modelscope"],
        default="auto",
        help="Preferred model hub mirror (default: auto-probe fastest endpoint)",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if local SHA256 matches")
    args = parser.parse_args()

    download_all_models(models_dir=args.models_dir, preferred_mirror=args.mirror, force=args.force)


if __name__ == "__main__":
    main()
