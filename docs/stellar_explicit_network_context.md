# Stellar Explicit Network Context Contract (`[PROD-AUDIT AI-085]` / Issue `#861`)

## Production Contract & Ownership

- **Owner**: Deen Bridge AI Platform & Stellar Integration (`stellar.py`, `stellar_network_guard.py`, `main.py`).
- **Custody Boundary**: Strictly read-only and non-custodial. The service never signs transactions, never submits envelopes, and immediately refuses secret keys (`S...`) or seed phrases (`SECRET_KEY_FORBIDDEN`) without logging or echoing caller inputs.
- **Explicit Network Requirement**:
  - Canonical networks: `testnet` (`Test SDF Network ; September 2015`) and `public` (`Public Global Stellar Network ; September 2015`; `mainnet`/`pubnet` normalize to `public`).
  - Pre-provider checks (`enforce_explicit_stellar_network_context`) enforce **network**, **asset**, **canonical issuer**, **ledger freshness** (`DEFAULT_MAX_LEDGER_LAG = 120`), and **verification evidence** (`tx_hash` format and prompt-injection metadata guard) prior to any Horizon or backend provider call.
  - Any request carrying an explicit `network` / `stellar_network` that is missing (when `STELLAR_REQUIRE_EXPLICIT_NETWORK=true`), unsupported, or contradictory with the service's configured `STELLAR_NETWORK` fails closed with HTTP `400` before touching upstream providers.

## Failure Modes

| Error Code | Trigger | Provider Access | HTTP Status |
| --- | --- | --- | --- |
| `SECRET_KEY_FORBIDDEN` | Input contains `S...` secret key or seed-phrase marker | Blocked | `400` |
| `MISSING_NETWORK_CONTEXT` | Empty/missing network under explicit mode | Blocked | `400` |
| `UNSUPPORTED_NETWORK_CONTEXT` | Network not in `{testnet, public, mainnet, pubnet}` | Blocked | `400` |
| `CONTRADICTORY_NETWORK_CONTEXT` | Request network disagrees with configured `STELLAR_NETWORK` | Blocked | `400` |
| `INVALID_SERVICE_NETWORK_CONFIG` | Service `STELLAR_NETWORK` env var is malformed | Blocked | `400` |
| `INVALID_ASSET_ISSUER_PAIR` | Lookalike USDC issuer or native XLM with issuer | Blocked | `400` |
| `STALE_OR_INVALID_LEDGER_FRESHNESS` | `ledger_sequence <= 0` or `latest_ledger - ledger_sequence > max_ledger_lag` | Blocked | `400` |
| `INVALID_VERIFICATION_EVIDENCE` | Malformed 64-hex `tx_hash` or untrusted prompt-injection payload | Blocked | `400` |

## Configuration, Retention, Observability & Rollback

- **Configuration**:
  - `STELLAR_NETWORK`: Deployment network (`testnet` or `public`; default `testnet`).
  - `STELLAR_REQUIRE_EXPLICIT_NETWORK`: Set `true` (`1`/`yes`) to require every caller of `/zakat` and Stellar chat enrichments to supply `network` / `stellar_network` explicitly; default `false` preserves backwards compatibility for legacy callers while still rejecting invalid or contradictory explicit `network` values and malformed `STELLAR_NETWORK` configs.
- **Retention & Privacy**: Rejected inputs, secret-shaped strings, and untrusted metadata are never persisted or echoed in logs or error payloads.
- **Observability**: `GET /stellar/info` reports `network`, `require_explicit_network`, and feature `"explicit-network-context-guard"`. `POST /stellar/network/context/check` returns deterministic boolean `checks` (`network`, `asset_issuer`, `freshness`, `evidence`) and structured `warnings`.
- **Rollback**: Set `STELLAR_REQUIRE_EXPLICIT_NETWORK=false` to immediately restore legacy default-to-`STELLAR_NETWORK` behavior without redeploying code, or revert the commit cleanly.
