"""Deterministic unit, integration, and evaluation coverage for explicit Stellar network context (#861 / AI-085)."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException
from stellar_sdk.exceptions import NotFoundError

import stellar
from errors import APIException
from stellar import (
    ExplicitNetworkContextCheckRequest,
    PurchaseTransaction,
    ZakatRequest,
    build_chat_purchase_context,
    build_chat_zakat_context,
    check_explicit_network_context,
    explorer_url,
    fetch_usdc_balance,
    horizon_url,
    resolve_stellar_operation_network,
    stellar_info,
    usdc_issuer,
    zakat_for_account,
)
from stellar_network_guard import (
    CANONICAL_ASSET_ISSUERS,
    PUBLIC_PASSPHRASE,
    TESTNET_PASSPHRASE,
    enforce_explicit_stellar_network_context,
)

VALID_PUBLIC_KEY = "GBBD47IF6LWK7P7MDEVSCWR7DPUWV3NY3DTQEVFL4NAT4AQH3ZLLFLA5"
SYNTHETIC_SECRET = "S" + "A" * 55
VALID_TX_HASH = "e" * 64


def test_enforce_explicit_network_context_blocks_missing_unsupported_and_contradictory() -> None:
    missing = enforce_explicit_stellar_network_context(requested_network=None, configured_network="testnet")
    assert missing.ok is False
    assert missing.error_code == "MISSING_NETWORK_CONTEXT"
    assert missing.non_custodial is True

    unsupported = enforce_explicit_stellar_network_context(requested_network="futurenet", configured_network="testnet")
    assert unsupported.ok is False
    assert unsupported.error_code == "UNSUPPORTED_NETWORK_CONTEXT"

    contradictory = enforce_explicit_stellar_network_context(requested_network="public", configured_network="testnet")
    assert contradictory.ok is False
    assert contradictory.error_code == "CONTRADICTORY_NETWORK_CONTEXT"


def test_enforce_asset_issuer_freshness_evidence_and_secret_refusal() -> None:
    secret_decision = enforce_explicit_stellar_network_context(
        requested_network="testnet",
        configured_network="testnet",
        payload=f"never forward {SYNTHETIC_SECRET}",
    )
    assert secret_decision.ok is False
    assert secret_decision.error_code == "SECRET_KEY_FORBIDDEN"
    assert SYNTHETIC_SECRET not in (secret_decision.error_message or "")

    lookalike = enforce_explicit_stellar_network_context(
        requested_network="public",
        configured_network="public",
        asset_code="USDC",
        issuer="G" + "B" * 55,
    )
    assert lookalike.ok is False
    assert lookalike.error_code == "INVALID_ASSET_ISSUER_PAIR"

    stale = enforce_explicit_stellar_network_context(
        requested_network="testnet",
        configured_network="testnet",
        ledger_sequence=1000,
        latest_ledger=1200,
        max_ledger_lag=120,
    )
    assert stale.ok is False
    assert stale.error_code == "STALE_OR_INVALID_LEDGER_FRESHNESS"

    bad_evidence = enforce_explicit_stellar_network_context(
        requested_network="public",
        configured_network="public",
        tx_hash="not-a-valid-64-hex-hash",
    )
    assert bad_evidence.ok is False
    assert bad_evidence.error_code == "INVALID_VERIFICATION_EVIDENCE"

    ok_public = enforce_explicit_stellar_network_context(
        requested_network="mainnet",
        configured_network="public",
        asset_code="USDC",
        issuer=CANONICAL_ASSET_ISSUERS["public"]["USDC"],
        ledger_sequence=5000,
        latest_ledger=5050,
        tx_hash=VALID_TX_HASH,
    )
    assert ok_public.ok is True
    assert ok_public.network == "public"
    assert ok_public.network_passphrase == PUBLIC_PASSPHRASE
    assert ok_public.checks == {"network": True, "asset_issuer": True, "freshness": True, "evidence": True}


def test_pre_provider_blocking_testnet_mainnet_and_provider_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stellar, "STELLAR_NETWORK", "testnet")
    monkeypatch.setattr(stellar, "STELLAR_REQUIRE_EXPLICIT_NETWORK", True)

    with patch.object(stellar, "Server") as mock_server:
        with pytest.raises(APIException) as missing_exc:
            fetch_usdc_balance(VALID_PUBLIC_KEY, network=None)
        assert missing_exc.value.status_code == 400
        assert "MISSING_NETWORK_CONTEXT" in missing_exc.value.detail

        with pytest.raises(APIException) as contradict_exc:
            fetch_usdc_balance(VALID_PUBLIC_KEY, network="public")
        assert contradict_exc.value.status_code == 400
        assert "CONTRADICTORY_NETWORK_CONTEXT" in contradict_exc.value.detail

        with pytest.raises(APIException) as secret_exc:
            fetch_usdc_balance(SYNTHETIC_SECRET, network="testnet")
        assert secret_exc.value.status_code == 400
        assert "SECRET_KEY_FORBIDDEN" in secret_exc.value.detail
        mock_server.assert_not_called()

    # Mainnet alias ('mainnet' -> 'public') deterministic Horizon & provider failure coverage
    monkeypatch.setattr(stellar, "STELLAR_NETWORK", "mainnet")
    assert resolve_stellar_operation_network("public") == "public"
    assert horizon_url("public") == "https://horizon.stellar.org"
    assert usdc_issuer("public") == CANONICAL_ASSET_ISSUERS["public"]["USDC"]
    assert explorer_url(VALID_TX_HASH, network="public").endswith(f"/public/tx/{VALID_TX_HASH}")

    mainnet_server = MagicMock()
    mainnet_server.accounts.return_value.account_id.return_value.call.return_value = {
        "balances": [
            {
                "asset_code": "USDC",
                "asset_issuer": CANONICAL_ASSET_ISSUERS["public"]["USDC"],
                "balance": "400.0000000",
            }
        ]
    }
    with patch.object(stellar, "Server", return_value=mainnet_server):
        assert fetch_usdc_balance(VALID_PUBLIC_KEY, network="public") == Decimal("400.0000000")

    failing_server = MagicMock()
    failing_server.accounts.return_value.account_id.return_value.call.side_effect = NotFoundError(MagicMock())
    with patch.object(stellar, "Server", return_value=failing_server):
        with pytest.raises(HTTPException) as not_found_exc:
            fetch_usdc_balance(VALID_PUBLIC_KEY, network="public")
        assert not_found_exc.value.status_code == 404
        assert "public" in not_found_exc.value.detail


def test_http_and_chat_endpoints_enforce_explicit_network_context(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stellar, "STELLAR_NETWORK", "testnet")
    monkeypatch.setattr(stellar, "STELLAR_REQUIRE_EXPLICIT_NETWORK", True)

    info = asyncio.run(stellar_info())
    assert info["network"] == "testnet"
    assert info["require_explicit_network"] is True
    assert "explicit-network-context-guard" in info["features"]

    ok_check = asyncio.run(
        check_explicit_network_context(
            ExplicitNetworkContextCheckRequest(
                network="testnet",
                asset_code="USDC",
                ledger_sequence=100,
                latest_ledger=120,
                tx_hash=VALID_TX_HASH,
            )
        )
    )
    assert ok_check["ok"] is True
    assert ok_check["network_passphrase"] == TESTNET_PASSPHRASE

    with pytest.raises(APIException) as bad_check:
        asyncio.run(check_explicit_network_context(ExplicitNetworkContextCheckRequest(network="public")))
    assert bad_check.value.status_code == 400
    assert "CONTRADICTORY_NETWORK_CONTEXT" in bad_check.value.detail

    req = ZakatRequest(public_key=VALID_PUBLIC_KEY, nisab_usd=50.0, network="testnet")
    with patch.object(stellar, "fetch_usdc_balance", return_value=Decimal("200.0000000")):
        zakat_res = asyncio.run(zakat_for_account(req.public_key, req.nisab_usd, network=req.network))
    assert zakat_res.network == "testnet"
    assert zakat_res.zakat_due == "5.0000000"

    # Chat zakat & purchase context reject missing/contradictory network before provider access
    chat_missing = asyncio.run(build_chat_zakat_context(f"How much zakat for {VALID_PUBLIC_KEY}?", network=None))
    assert chat_missing is not None and chat_missing.info.calculated is False
    assert "MISSING_NETWORK_CONTEXT" in chat_missing.prompt_block

    with pytest.raises(APIException) as chat_purchase_err:
        asyncio.run(
            build_chat_purchase_context(
                "Did my payment go through?",
                transactions=[PurchaseTransaction(hash=VALID_TX_HASH, amount="10")],
                network="public",
            )
        )
    assert "CONTRADICTORY_NETWORK_CONTEXT" in chat_purchase_err.value.detail
