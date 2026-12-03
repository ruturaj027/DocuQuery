
import os
import secrets
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

# Local development configuration.
# Azure App Service environment variables take priority.
load_dotenv(BASE_DIR / ".env", override=False)

# Limit native BLAS/OpenMP thread pools.
for _thread_limit in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thread_limit, "1")


def _get_env(name, default=""):
    return (os.getenv(name) or default).strip()


# --------------------------------------------------
# PINECONE CONFIGURATION
# --------------------------------------------------

PINECONE_API_KEY = _get_env("PINECONE_API_KEY")

PINECONE_INDEX_NAME = _get_env("PINECONE_INDEX_NAME")


# --------------------------------------------------
# GROQ CONFIGURATION
# --------------------------------------------------

GROQ_API_KEY = _get_env("GROQ_API_KEY")

GROQ_MODEL = _get_env(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

if not GROQ_MODEL:
    raise ValueError("GROQ_MODEL must not be empty.")

GROQ_MODELS = tuple(
    dict.fromkeys(
        [GROQ_MODEL]
        + [
            model.strip()
            for model in _get_env("GROQ_MODELS").split(",")
            if model.strip()
        ]
    )
)

GROQ_MAX_OUTPUT_TOKENS = int(
    _get_env("GROQ_MAX_OUTPUT_TOKENS", "4096")
)

if not 128 <= GROQ_MAX_OUTPUT_TOKENS <= 8192:
    raise ValueError(
        "GROQ_MAX_OUTPUT_TOKENS must be between 128 and 8192."
    )

GROQ_OUTPUT_TOKEN_OPTIONS = tuple(
    value
    for value in (128, 256, 512, 1024, 2048, 4096, 8192)
    if value <= GROQ_MAX_OUTPUT_TOKENS
)

GROQ_DEFAULT_MAX_OUTPUT_TOKENS = max(
    (
        value
        for value in GROQ_OUTPUT_TOKEN_OPTIONS
        if value <= 1024
    ),
    default=GROQ_OUTPUT_TOKEN_OPTIONS[0],
)


# --------------------------------------------------
# EMBEDDING CONFIGURATION
# --------------------------------------------------

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

TOP_K = int(_get_env("TOP_K", "5"))

if not 1 <= TOP_K <= 20:
    raise ValueError("TOP_K must be between 1 and 20.")

MAX_UPLOAD_SIZE_BYTES = 50 * 1024 * 1024
UPLOAD_REQUEST_OVERHEAD_BYTES = 1024 * 1024

DATABASE_PATH = _get_env(
    "DATABASE_PATH",
    str(BASE_DIR / "data" / "docuquery.db")
)

USER_STORAGE_DIR = Path(
    _get_env(
        "USER_STORAGE_DIR",
        str(BASE_DIR / "data" / "users")
    )
)

PASSWORD_RESET_MINUTES = int(
    _get_env("PASSWORD_RESET_MINUTES", "30")
)

SHOW_PASSWORD_RESET_LINK = (
    _get_env("SHOW_PASSWORD_RESET_LINK", "0") == "1"
)

SESSION_COOKIE_SECURE = (
    _get_env("SESSION_COOKIE_SECURE", "0") == "1"
)

ADMIN_EMAIL = _get_env("ADMIN_EMAIL")
ADMIN_PASSWORD = _get_env("ADMIN_PASSWORD")


# --------------------------------------------------
# SECRET KEY
# --------------------------------------------------

def _load_secret_key():
    """Load the session signing key from the environment or local file."""

    configured = _get_env("SECRET_KEY")

    if configured:
        return configured

    secret_path = BASE_DIR / "data" / "secret_key"

    if secret_path.exists():
        stored = secret_path.read_text(
            encoding="utf-8"
        ).strip()

        if stored:
            return stored

    secret_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    generated = secrets.token_hex(32)

    secret_path.write_text(
        generated,
        encoding="utf-8"
    )

    return generated


SECRET_KEY = _load_secret_key()
