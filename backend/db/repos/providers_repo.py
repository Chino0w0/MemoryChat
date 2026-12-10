from __future__ import annotations

import json
import sqlite3
from typing import get_args

from contracts import ApiKeyAction, ProviderConfig, ProviderProtocol, ProviderPublic, validate_api_key_action
from security import mask_api_key, validate_provider_base_url

from ..connection import SQLiteConnection, utc_now


def _same_base_url(saved: str, normalized: str) -> bool:
    try:
        return validate_provider_base_url(saved) == normalized
    except ValueError:
        return False


class ProvidersRepo(SQLiteConnection):
    """Provider records; only internal configuration carries a plaintext key."""

    def list_providers(self) -> list[ProviderPublic]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM model_providers ORDER BY created_at ASC").fetchall()
        return [self._row_to_provider_public(r) for r in rows]

    def get_provider(self, provider_id: str) -> ProviderPublic | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM model_providers WHERE id = ?", (provider_id,)).fetchone()
        return self._row_to_provider_public(row) if row else None

    def get_provider_config(self, provider_id: str) -> ProviderConfig | None:
        """Internal-only credential lookup for outbound LLM calls."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM model_providers WHERE id = ?", (provider_id,)).fetchone()
        return self._row_to_provider_config(row) if row else None

    def get_provider_key_for_base_url(self, provider_id: str, normalized_base_url: str) -> str:
        saved = self.get_provider_config(provider_id)
        return saved.api_key if saved and _same_base_url(saved.base_url, normalized_base_url) else ""

    def upsert_provider(
        self,
        provider_id: str,
        name: str,
        base_url: str,
        models: list[str],
        api_key: str = "",
        is_enabled: bool = True,
        *,
        protocol: ProviderProtocol = "openai",
        api_key_action: ApiKeyAction | None = None,
    ) -> ProviderPublic:
        safe_base_url = validate_provider_base_url(base_url)
        cleaned_models = [m.strip() for m in models if m and m.strip()]
        if not cleaned_models:
            raise ValueError("At least one model ID is required")

        if protocol not in get_args(ProviderProtocol):
            raise ValueError("Unsupported provider protocol")
        if api_key_action not in (None, *get_args(ApiKeyAction)):
            raise ValueError("Unsupported API key action")
        provider_id = provider_id.strip()
        now = utc_now()
        stripped_key = (api_key or "").strip()
        validate_api_key_action(api_key_action, stripped_key)
        with self._connect(write=True) as conn:
            prev = conn.execute(
                "SELECT api_key, base_url, created_at FROM model_providers WHERE id = ?",
                (provider_id,),
            ).fetchone()
            # 密钥属于原地址，更换地址时绝不把旧凭据顺手带到新目的地。
            saved_key = (prev["api_key"] or "") if prev and _same_base_url(prev["base_url"], safe_base_url) else ""
            final_key = "" if api_key_action == "clear" else (stripped_key or saved_key)
            created_at = prev["created_at"] if prev else now
            conn.execute(
                """
                INSERT INTO model_providers (id, name, base_url, api_key, models_json, is_enabled, created_at, protocol)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    base_url = excluded.base_url,
                    api_key = excluded.api_key,
                    models_json = excluded.models_json,
                    is_enabled = excluded.is_enabled,
                    protocol = excluded.protocol
                """,
                (
                    provider_id,
                    name.strip(),
                    safe_base_url,
                    final_key,
                    json.dumps(cleaned_models, ensure_ascii=False),
                    int(is_enabled),
                    created_at,
                    protocol,
                ),
            )
            row = conn.execute("SELECT * FROM model_providers WHERE id = ?", (provider_id,)).fetchone()
        return self._row_to_provider_public(row)

    def delete_provider(self, provider_id: str) -> bool:
        with self._connect(write=True) as conn:
            cur = conn.execute("DELETE FROM model_providers WHERE id = ?", (provider_id,))
        return cur.rowcount > 0

    @staticmethod
    def _row_to_provider_public(row: sqlite3.Row) -> ProviderPublic:
        raw_key = str(row["api_key"] or "")
        return ProviderPublic(
            id=row["id"],
            name=row["name"],
            base_url=row["base_url"],
            models=json.loads(row["models_json"] or "[]"),
            is_enabled=bool(row["is_enabled"]),
            has_key=bool(raw_key.strip()),
            masked_key=mask_api_key(raw_key),
            created_at=row["created_at"],
            protocol=row["protocol"] if "protocol" in row.keys() else "openai",
        )

    @staticmethod
    def _row_to_provider_config(row: sqlite3.Row) -> ProviderConfig:
        return ProviderConfig(
            id=row["id"],
            name=row["name"],
            base_url=row["base_url"],
            models=json.loads(row["models_json"] or "[]"),
            api_key=str(row["api_key"] or ""),
            is_enabled=bool(row["is_enabled"]),
            created_at=row["created_at"],
            protocol=row["protocol"] if "protocol" in row.keys() else "openai",
        )
