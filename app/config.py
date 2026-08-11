import os
from pathlib import Path
from typing import Set

try:
    from pydantic_settings import BaseSettings
except ModuleNotFoundError:
    class BaseSettings:
        def __init__(self):
            env_file = Path(getattr(self.Config, "env_file", ".env"))
            if env_file.exists():
                for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, value = line.split("=", 1)
                    key = key.strip()
                    value = value.strip().strip("\"'")
                    if key:
                        os.environ.setdefault(key, value)

            for name in getattr(self, "__annotations__", {}):
                setattr(self, name, os.getenv(name, getattr(self.__class__, name)))


class Settings(BaseSettings):
    API_KEYS: str = "my-secret-key-123"  # 多个 key 用逗号分隔

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()
VALID_API_KEYS: Set[str] = set(key.strip() for key in settings.API_KEYS.split(",") if key.strip())
