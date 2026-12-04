"""Resolve local and Hugging Face Hub model checkpoints."""

from pathlib import Path
import re


DEFAULT_HF_REPO_ID = "robbyant/lingbot-map"
DEFAULT_HF_CHECKPOINT_FILENAME = "lingbot-map.pt"
_CHECKPOINT_SUFFIXES = (".pt", ".pth", ".ckpt", ".safetensors", ".bin")
_REPO_ID = re.compile(r"\b[\w.-]+\b/\b[\w.-]{1,96}\b")


def _hub_target(spec: str | Path) -> tuple[str, str] | None:
    value = str(spec)
    if not value.strip():
        raise ValueError("checkpoint specification must not be empty")

    if value.startswith(("/", "./", "../", "~")) or "\\" in value:
        return None

    if value.startswith("hf://"):
        parts = value.removeprefix("hf://").split("/", 2)
        repo_id = "/".join(parts[:2])
        filename = parts[2] if len(parts) == 3 else DEFAULT_HF_CHECKPOINT_FILENAME
    else:
        repo_id, separator, filename = value.partition(":")
        if not separator:
            if value.lower().endswith(_CHECKPOINT_SUFFIXES):
                return None
            filename = DEFAULT_HF_CHECKPOINT_FILENAME

    if (
        not _REPO_ID.fullmatch(repo_id)
        or ".." in repo_id
        or "--" in repo_id
        or repo_id.endswith(".git")
    ):
        return None
    if any(part in ("", ".", "..") for part in filename.split("/")):
        return None

    return repo_id, filename


def is_hf_checkpoint_spec(spec: str | Path) -> bool:
    """Identify a Hub reference, giving an existing local file precedence."""
    return _hub_target(spec) is not None and not Path(spec).is_file()


def resolve_checkpoint_path(spec: str | Path) -> Path:
    """Return a local checkpoint path, using the Hub cache on download failure."""
    target = _hub_target(spec)
    try:
        path = Path(spec).expanduser()
    except RuntimeError as exc:
        raise FileNotFoundError(f"Cannot expand checkpoint path: {spec}") from exc

    if path.is_file():
        return path.resolve()

    if target is None:
        raise FileNotFoundError(f"Checkpoint file not found: {spec}")

    from huggingface_hub import hf_hub_download

    fallback_errors: list[type[BaseException]] = [OSError, RuntimeError]
    try:
        from httpx import HTTPError as HttpxError
    except ImportError:
        pass
    else:
        fallback_errors.append(HttpxError)

    try:
        from huggingface_hub.errors import (
            HfHubHTTPError,
            LocalEntryNotFoundError,
        )
    except ImportError:
        pass
    else:
        fallback_errors.extend((HfHubHTTPError, LocalEntryNotFoundError))

    caught = tuple(fallback_errors)
    repo_id, filename = target
    try:
        downloaded = hf_hub_download(repo_id=repo_id, filename=filename)
    except caught:
        try:
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_files_only=True,
            )
        except caught as exc:
            raise FileNotFoundError(
                f"Could not download {filename} from {repo_id} or find it in the Hub cache. "
                "Check network connectivity or pass --set model.checkpoint_path=/path/to/lingbot-map.pt"
            ) from exc

    return Path(downloaded).resolve()
