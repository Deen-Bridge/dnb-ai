"""Deterministic fixtures for lookalike-USDC prevention (#863).

Everything runs offline: Horizon is mocked with recorded-shape payloads for
testnet and mainnet (public), lookalike issuers, stale/malformed evidence,
and provider failure. No real keys, tokens, or network calls.
"""

from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

import stellar
from stellar import (
    USDC_ISSUERS,
    canonical_network_name,
    fetch_usdc_balance,
    horizon_url,
    normalize_transaction,
    usdc_issuer,
)

# Structurally valid public keys used only as fixture identities.
WALLET = "GBBD47IF6LWK7P7MDEVSCWR7DPUWV3NY3DTQEVFL4NAT4AQH3ZLLFLA5"
TESTNET_ISSUER = USDC_ISSUERS["testnet"]
MAINNET_ISSUER = USDC_ISSUERS["public"]
TX_HASH = "a" * 64


def balance_entry(amount, issuer, asset_type="credit_alphanum4"):
    return {
        "asset_type": asset_type,
        "asset_code": "USDC",
        "asset_issuer": issuer,
        "balance": amount,
    }


def server_returning(payload):
    server = MagicMock()
    server.accounts.return_value.account_id.return_value.call.return_value = payload
    return server


def fetch(payload, network="testnet"):
    server = server_returning(payload)
    with patch.object(stellar, "Server", return_value=server) as server_cls:
        result = fetch_usdc_balance(WALLET, network=network)
    return result, server_cls


class TestCanonicalNetwork:
    @pytest.mark.parametrize(
        "name,expected",
        [("testnet", "testnet"), ("public", "public"), ("mainnet", "public"), (" Mainnet ", "public")],
    )
    def test_aliases_resolve(self, name, expected):
        assert canonical_network_name(name) == expected

    def test_mainnet_never_falls_back_to_testnet(self):
        assert horizon_url("mainnet") == "https://horizon.stellar.org"
        assert usdc_issuer("mainnet") == MAINNET_ISSUER
        assert usdc_issuer("testnet") == TESTNET_ISSUER

    def test_unknown_network_fails_closed_before_provider(self):
        with patch.object(stellar, "Server") as server_cls:
            with pytest.raises(HTTPException) as exc:
                fetch_usdc_balance(WALLET, network="futurenet")
        assert exc.value.status_code == 500
        server_cls.assert_not_called()


class TestPreProviderChecks:
    def test_secret_key_never_reaches_provider(self):
        with patch.object(stellar, "Server") as server_cls:
            with pytest.raises(HTTPException) as exc:
                fetch_usdc_balance("S" + "A" * 55, network="testnet")
        assert exc.value.status_code == 400
        server_cls.assert_not_called()

    def test_invalid_key_never_reaches_provider(self):
        with patch.object(stellar, "Server") as server_cls:
            with pytest.raises(HTTPException):
                fetch_usdc_balance("not-a-key", network="public")
        server_cls.assert_not_called()


class TestCanonicalBalanceFixtures:
    def test_valid_testnet_usdc(self):
        result, server_cls = fetch({"account_id": WALLET, "balances": [balance_entry("12.5000000", TESTNET_ISSUER)]})
        assert result == Decimal("12.5000000")
        server_cls.assert_called_once_with("https://horizon-testnet.stellar.org")

    def test_valid_mainnet_usdc_via_alias(self):
        result, server_cls = fetch(
            {"account_id": WALLET, "balances": [balance_entry("99.0000000", MAINNET_ISSUER)]},
            network="mainnet",
        )
        assert result == Decimal("99.0000000")
        server_cls.assert_called_once_with("https://horizon.stellar.org")

    @pytest.mark.parametrize(
        "network,issuer",
        [("testnet", MAINNET_ISSUER), ("public", TESTNET_ISSUER), ("mainnet", TESTNET_ISSUER)],
    )
    def test_wrong_network_issuer_is_not_usdc(self, network, issuer):
        result, _ = fetch({"balances": [balance_entry("500.0000000", issuer)]}, network=network)
        assert result is None

    def test_lookalike_alongside_canonical_counts_only_canonical(self):
        payload = {
            "balances": [
                balance_entry("1000000.0000000", MAINNET_ISSUER),  # lookalike on testnet
                balance_entry("3.2500000", TESTNET_ISSUER),
            ]
        }
        result, _ = fetch(payload, network="testnet")
        assert result == Decimal("3.2500000")

    def test_no_canonical_trustline_returns_none(self):
        result, _ = fetch({"balances": [{"asset_type": "native", "balance": "100.0"}]})
        assert result is None


class TestProviderEvidenceFailsClosed:
    @pytest.mark.parametrize(
        "payload",
        [
            {"account_id": MAINNET_ISSUER, "balances": [balance_entry("1.0", TESTNET_ISSUER)]},  # other account
            {"balances": "not-a-list"},
            {"balances": [balance_entry("1.0", TESTNET_ISSUER), balance_entry("2.0", TESTNET_ISSUER)]},  # duplicate
            {"balances": [balance_entry("not-a-number", TESTNET_ISSUER)]},
            {"balances": [balance_entry("-5.0000000", TESTNET_ISSUER)]},
            {"balances": [balance_entry("1.00000001", TESTNET_ISSUER)]},  # beyond 7dp
            {"balances": [balance_entry("1.0", TESTNET_ISSUER, asset_type="native")]},
            {"last_modified_ledger": "yesterday", "balances": [balance_entry("1.0", TESTNET_ISSUER)]},
            {"last_modified_ledger": -1, "balances": [balance_entry("1.0", TESTNET_ISSUER)]},
            ["not", "a", "dict"],
        ],
    )
    def test_unverifiable_evidence_is_502_not_no_trustline(self, payload):
        server = server_returning(payload)
        with patch.object(stellar, "Server", return_value=server):
            with pytest.raises(HTTPException) as exc:
                fetch_usdc_balance(WALLET, network="testnet")
        assert exc.value.status_code == 502

    def test_provider_failure_is_sanitized_503(self):
        server = MagicMock()
        server.accounts.return_value.account_id.return_value.call.side_effect = RuntimeError(
            "upstream exploded with sensitive detail"
        )
        with patch.object(stellar, "Server", return_value=server):
            with pytest.raises(HTTPException) as exc:
                fetch_usdc_balance(WALLET, network="public")
        assert exc.value.status_code == 503
        assert "sensitive detail" not in str(exc.value.detail)


class TestPurchaseLookalike:
    def test_lookalike_purchase_is_not_quoted_as_usdc(self):
        with patch.object(stellar, "STELLAR_NETWORK", "testnet"):
            tx = normalize_transaction(
                {"hash": TX_HASH, "amount": "10", "asset": "USDC", "assetIssuer": MAINNET_ISSUER}
            )
        assert tx is not None
        assert tx.asset == "USDC (lookalike, unverified issuer)"
        assert tx.asset_issuer == MAINNET_ISSUER

    def test_canonical_purchase_stays_usdc(self):
        with patch.object(stellar, "STELLAR_NETWORK", "testnet"):
            tx = normalize_transaction(
                {"hash": TX_HASH, "amount": "10", "asset": "USDC", "asset_issuer": TESTNET_ISSUER}
            )
        assert tx is not None
        assert tx.asset == "USDC"
