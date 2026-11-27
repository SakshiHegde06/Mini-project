import os
from dataclasses import dataclass
from pathlib import Path

FASTAPI_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv_file(env_path: Path) -> None:
    """Loads key=value pairs from a local .env file without overriding OS env vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv_file(FASTAPI_ROOT / ".env")


def _parse_csv_env(name: str) -> list[str]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    model_dir: Path
    dr_model_filename: str
    dr_uwf_model_filename: str
    dme_model_filename: str
    device: str
    max_image_bytes: int
    host: str
    port: int
    cors_allowed_origins: list[str]
    log_level: str

    @property
    def dr_model_path(self) -> Path:
        return (self.model_dir / self.dr_model_filename).resolve()

    @property
    def dr_uwf_model_path(self) -> Path:
        return (self.model_dir / self.dr_uwf_model_filename).resolve()

    @property
    def dme_model_path(self) -> Path:
        return (self.model_dir / self.dme_model_filename).resolve()


def get_settings() -> Settings:
    raw_model_dir = os.getenv("MODEL_DIR", str(FASTAPI_ROOT / "models"))
    model_dir = Path(raw_model_dir)
    if not model_dir.is_absolute():
        model_dir = (FASTAPI_ROOT / model_dir).resolve()

    return Settings(
        model_dir=model_dir,
        dr_model_filename=os.getenv("DR_MODEL_FILENAME", "dr_model.pth"),
        dr_uwf_model_filename=os.getenv("DR_UWF_MODEL_FILENAME", "dr_uwf_model.pth"),
        dme_model_filename=os.getenv("DME_MODEL_FILENAME", "dme_model.pth"),
        device=os.getenv("TORCH_DEVICE", "cpu"),
        max_image_bytes=int(os.getenv("MAX_IMAGE_BYTES", str(10 * 1024 * 1024))),
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        cors_allowed_origins=_parse_csv_env("CORS_ALLOWED_ORIGINS"),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )
