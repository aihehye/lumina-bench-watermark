"""Sign asset records using a local Ed25519 identity."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from PIL import Image

from .watermark import extract

_process_lock = Lock()


@dataclass(frozen=True)
class Verification:
    status: str
    asset_id: str | None = None
    confidence: float = 0.0
    signature_valid: bool | None = None
    exact_file: bool = False
    record: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def registry_path(path: Path | None = None) -> Path:
    return Path(path or os.environ.get("LUMINA_SHIELD_REGISTRY") or "~/.lumina-shield/registry.json").expanduser().resolve()


def _canonical(record: dict) -> bytes:
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _atomic_write(path: Path, data: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def _lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with _process_lock, path.with_suffix(path.suffix + ".lock").open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)


def _read(path: Path) -> dict:
    if not path.exists():
        return {"version": 1, "records": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["version"] != 1 or not isinstance(data["records"], dict):
            raise ValueError
        return data
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"The registry at {path} is damaged or uses an unsupported format.") from error


def register(
    asset_id: str, creator: str, source: bytes, protected: bytes, preset: str, engine: str,
    canonical_url: str | None = None, registry: Path | None = None,
) -> dict:
    path = registry_path(registry)
    key_path = path.with_suffix(path.suffix + ".key")
    with _lock(path):
        data = _read(path)
        if asset_id in data["records"]:
            raise FileExistsError("An asset ID collided with an existing record. Run protect again.")
        if key_path.exists():
            key = Ed25519PrivateKey.from_private_bytes(key_path.read_bytes())
        elif "public_key" in data:
            raise ValueError(f"The registry signing key is missing at {key_path}.")
        else:
            key = Ed25519PrivateKey.generate()
            _atomic_write(key_path, key.private_bytes_raw())
        public_key = key.public_key().public_bytes_raw().hex()
        if data.get("public_key", public_key) != public_key:
            raise ValueError("The signing key does not match this registry.")
        record = {
            "asset_id": asset_id, "creator": creator, "created_at": datetime.now(timezone.utc).isoformat(),
            "source_sha256": sha256(source).hexdigest(), "protected_sha256": sha256(protected).hexdigest(),
            "canonical_url": canonical_url, "preset": preset, "engine": engine,
        }
        record["signature"] = key.sign(_canonical(record)).hex()
        data["public_key"] = public_key
        data["records"][asset_id] = record
        _atomic_write(path, json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8"))
    return record


def verify(
    image: Image.Image, image_bytes: bytes, registry: Path | None = None, engine: str | None = None,
) -> Verification:
    path = registry_path(registry)
    if path.exists():
        with _lock(path):
            data = _read(path)
            key_path = path.with_suffix(path.suffix + ".key")
            pinned_key = Ed25519PrivateKey.from_private_bytes(key_path.read_bytes()).public_key().public_bytes_raw() if key_path.exists() else None
    else:
        data = {"records": {}}
        pinned_key = None
    engines = (engine,) if engine else ("classical",)
    if engine is None and any(
        isinstance(record, dict) and record.get("engine") == "trustmark"
        for record in data["records"].values()
    ):
        engines += ("trustmark",)
    found = None
    for candidate in engines:
        found = extract(image, candidate)
        if found:
            break
    if found is None:
        return Verification("no_stamp")
    record = data["records"].get(found.asset_id)
    if record is None:
        return Verification("unregistered", found.asset_id, found.confidence)
    try:
        signed = dict(record)
        signature = bytes.fromhex(signed.pop("signature"))
        key_bytes = bytes.fromhex(data["public_key"])
        if pinned_key is not None and key_bytes != pinned_key:
            raise InvalidSignature
        public_key = Ed25519PublicKey.from_public_bytes(key_bytes)
        public_key.verify(signature, _canonical(signed))
        if signed["asset_id"] != found.asset_id or signed["engine"] != found.engine:
            raise InvalidSignature
        exact = sha256(image_bytes).hexdigest() == signed["protected_sha256"]
    except (InvalidSignature, KeyError, TypeError, ValueError):
        return Verification("invalid_signature", found.asset_id, found.confidence, False)
    return Verification("verified", found.asset_id, found.confidence, True, exact, record)
