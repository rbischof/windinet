"""
Checkpoint management for WinDiNet.

Downloads pretrained checkpoints from HuggingFace Hub on first use
and caches them locally. All scripts that need checkpoints should
call ``ensure_checkpoint()`` to resolve paths.
"""

from pathlib import Path

from huggingface_hub import hf_hub_download

HF_REPO = "rabischof/windinet"

# Mapping from logical name to filename on HuggingFace Hub
CHECKPOINT_FILES = {
    "dit": "dit.safetensors",
    "scalar_embedding": "scalar_embedding.safetensors",
    "vae_decoder": "vae_decoder.safetensors",
}

# Subfolders of the Hub repo that hold the DPA models (arXiv 2611.31651)
DPA_SUBFOLDERS = ("dpa-ltxv", "dpa-wan2.2")


def hub_file(filename: str, repo: str = HF_REPO) -> str:
    """Path of a file of the Hub repo `repo`, downloaded (and cached by huggingface_hub) on first use.

    `repo` may also be a local directory with the Hub repo's layout, e.g. to test weights before they are uploaded.
    """
    if Path(repo).is_dir():
        path = Path(repo) / filename
        if not path.is_file():
            raise FileNotFoundError(f"{filename} not found in the local checkpoint directory {repo}")
        return str(path.resolve())
    return hf_hub_download(repo_id=repo, filename=filename)


def ensure_checkpoint(name_or_path: str, repo: str = HF_REPO) -> str:
    """Resolve a checkpoint path, downloading from HuggingFace if needed.

    Args:
        name_or_path: Either a logical name ("dit", "scalar_embedding",
            "vae_decoder"), a file of a DPA subfolder of the Hub repo
            (e.g. "dpa-ltxv/dit.safetensors") or a filesystem path. If the
            path exists on disk, it is returned as-is. Logical names and
            Hub files are downloaded from HuggingFace Hub (cached
            automatically by huggingface_hub). Otherwise, raises
            FileNotFoundError.
        repo: Hub repo id, or a local directory with the same layout.

    Returns:
        Absolute path to the checkpoint file.
    """
    # Already exists on disk — return as-is
    p = Path(name_or_path)
    if p.exists():
        return str(p.resolve())

    # Check if it's a known logical name
    if name_or_path in CHECKPOINT_FILES:
        return hub_file(CHECKPOINT_FILES[name_or_path], repo)

    # A file of a DPA model's subfolder (e.g. "dpa-ltxv/vae.safetensors")
    if p.parts and p.parts[0] in DPA_SUBFOLDERS:
        return hub_file(p.as_posix(), repo)

    # Check if the basename matches a known file (e.g. "dit.safetensors")
    basename = p.name
    if basename in CHECKPOINT_FILES.values():
        return hub_file(basename, repo)

    raise FileNotFoundError(
        f"Checkpoint not found: {name_or_path}\n"
        f"Provide a valid path or one of: {', '.join(CHECKPOINT_FILES.keys())}"
    )
