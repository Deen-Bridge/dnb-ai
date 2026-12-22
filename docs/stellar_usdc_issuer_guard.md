# Stellar USDC issuer guard (#863)

## Production contract

Deen Bridge USDC is exactly one asset per network: code `USDC` issued by the
canonical issuer in `stellar.USDC_ISSUERS` (`public`:
`GA5ZSEJYB37JRC5AVCIA5MOP4RHTM335X2KGX3IHOJAPP5RE34K4KZVN`, Circle's mainnet
issuer; `testnet`: `GBBD47IF6LWK7P7MDEVSCWR7DPUWV3NY3DTQEVFL4NAT4AQH3ZLLFLA5`,
the platform test issuer). An asset with code `USDC` from any other issuer is
a lookalike: it is never counted as a balance and never quoted as USDC in
purchase history (it is labelled `USDC (lookalike, unverified issuer)`).

Ownership: the stellar integration in `stellar.py`. The service is read-only —
it never signs transactions and never requests, accepts, stores, or logs
secret keys; a secret-key-shaped input is refused before any provider access.

## Checks, in order

Before provider access (`fetch_usdc_balance`):

1. The public key is validated (secret keys are refused here).
2. The network is resolved fail-closed: `testnet` or `public`
   (`mainnet`/`pubnet` alias to `public`). An unknown network is a 500
   configuration error — it never silently falls back to testnet Horizon or
   the testnet issuer.
3. The canonical asset/issuer pair for that network is validated
   (`validate_asset_issuer_pair_for_provider`).

On the Horizon response (evidence checks):

- A payload naming a different account, a non-list `balances`, duplicate
  canonical trustlines, a wrong `asset_type`, malformed/negative/over-precise
  amounts, or malformed freshness evidence (`last_modified_ledger`) fails
  closed with a sanitized 502 — it is never read as "no trustline".
- Provider transport failure is a sanitized 503; raw provider errors are not
  echoed to clients. Unknown account remains 404.
- Only the exact canonical trustline contributes to the balance; lookalikes
  alongside it are ignored, not summed.

## Configuration

- `STELLAR_NETWORK`: `testnet` (default) or `public`/`mainnet`. Anything else
  fails closed at lookup time; fix the deployment env rather than relying on a
  fallback.
- No new secrets or credentials are introduced. Issuers are public constants;
  changing one is a reviewed code change, not an env override, so a stray env
  value cannot redirect balances to a lookalike issuer.

## Observability and retention

- Provider failures log network + exception type only; evidence failures log
  nothing from the payload. Balances and keys are not retained by this guard.
- CI (`pytest -q tests/`) runs the deterministic fixtures in
  `tests/test_stellar_lookalike_usdc.py`: valid testnet/mainnet, wrong-network
  issuer, lookalike alongside canonical, malformed/stale evidence, provider
  failure, and secret-key refusal — all offline, no keys or tokens.

## Deployment and rollback

- Deploy: no migration, no config change required for correctly configured
  `testnet`/`public` deployments. Deployments relying on the old silent
  testnet fallback for a misspelled/`mainnet` value will now either resolve
  `mainnet` correctly to public or fail closed — check `STELLAR_NETWORK`
  before rollout.
- Rollback: revert the commit. There is no data or schema change; behaviour
  returns to exact-issuer matching with silent testnet fallback. Watch for
  500 (bad network config), 502 (unverifiable Horizon evidence), and 503
  (provider unavailable) rates after deploy; a spike in 502s points at the
  Horizon provider, not at user wallets.
