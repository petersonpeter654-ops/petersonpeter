"""Tests for canonical ↔ venue symbol translation.

The subject is a specific class of accident: a name that resolves to a real,
tradeable contract that is not the one that was meant. Every test here is either
about refusing to make that mistake, or about failing early and legibly when the
name simply is not there.

The MT5 adapter is exercised through an injected module double — the real
library is Windows-only and cannot be installed on this machine.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest

from apex.adapters.brokers.symbols import SymbolMap, venue_base
from apex.domain.instrument import default_registry
from apex.errors import SymbolResolutionError
from apex.infra.clock import SimulatedClock

CLOCK = SimulatedClock(datetime(2026, 1, 15, 12, 0, tzinfo=UTC))

REGISTRY = default_registry()
EURUSD = REGISTRY.get("EUR_USD")
BTCUSD = REGISTRY.get("BTC_USD")

MAJORS = ("EUR_USD", "GBP_USD", "USD_JPY")


class TestVenueBase:
    def test_the_separator_is_removed_and_the_name_uppercased(self) -> None:
        assert venue_base("EUR_USD") == "EURUSD"
        assert venue_base("btc_usd") == "BTCUSD"

    def test_other_separators_are_handled_too(self) -> None:
        """Different venues punctuate differently; none of them change which
        instrument is named, which is why this transformation needs no evidence."""
        assert venue_base("EUR/USD") == "EURUSD"
        assert venue_base("EUR-USD") == "EURUSD"


class TestExactNames:
    def test_a_plainly_published_symbol_resolves(self) -> None:
        symbols = SymbolMap.resolve(
            canonical=MAJORS, published=["EURUSD", "GBPUSD", "USDJPY", "AUDUSD"]
        )
        assert symbols.to_venue("EUR_USD") == "EURUSD"
        assert symbols.suffix == ""

    def test_the_mapping_round_trips(self) -> None:
        """A position opened as EURUSDm and read back as anything else is a
        phantom to the reconciler, which then reports a mismatch that is not one."""
        symbols = SymbolMap.resolve(canonical=MAJORS, published=["EURUSDm", "GBPUSDm",
                                                                "USDJPYm"])
        for canonical in MAJORS:
            assert symbols.to_canonical(symbols.to_venue(canonical)) == canonical

    def test_lookup_is_case_insensitive_but_sending_is_not(self) -> None:
        """MT5 suffixes are commonly lowercase on otherwise uppercase names, and
        some servers are strict about it, so the venue's own spelling is kept."""
        symbols = SymbolMap.resolve(canonical=["EUR_USD"], published=["EURUSDm"])
        assert symbols.to_venue("eur_usd") == "EURUSDm"
        assert symbols.to_canonical("EURUSDM") == "EUR_USD"


class TestSuffixInference:
    def test_an_account_wide_suffix_is_derived(self) -> None:
        symbols = SymbolMap.resolve(
            canonical=MAJORS, published=["EURUSDm", "GBPUSDm", "USDJPYm", "XAUUSDm"]
        )
        assert symbols.suffix == "m"
        assert symbols.to_venue("USD_JPY") == "USDJPYm"

    def test_a_dotted_suffix_works_the_same_way(self) -> None:
        symbols = SymbolMap.resolve(
            canonical=MAJORS,
            published=["EURUSD.raw", "GBPUSD.raw", "USDJPY.raw"],
        )
        assert symbols.suffix == ".raw"

    def test_a_verbatim_name_beats_a_suffixed_one(self) -> None:
        """When both are visible, the literal name involves no guessing at all."""
        symbols = SymbolMap.resolve(
            canonical=MAJORS,
            published=["EURUSD", "EURUSDm", "GBPUSD", "GBPUSDm", "USDJPY", "USDJPYm"],
        )
        assert symbols.suffix == ""
        assert symbols.to_venue("EUR_USD") == "EURUSD"

    def test_one_stray_lookalike_cannot_win(self) -> None:
        """The reason inference derives a single account-wide suffix rather than
        matching each symbol on its own: BTCUSDT is a different instrument, and
        per-symbol matching would take it. The suffix 'T' explains one symbol;
        the empty suffix explains three."""
        symbols = SymbolMap.resolve(
            canonical=["EUR_USD", "GBP_USD", "BTC_USD"],
            published=["EURUSD", "GBPUSD", "BTCUSD", "BTCUSDT"],
        )
        assert symbols.to_venue("BTC_USD") == "BTCUSD"

    def test_a_name_far_longer_than_a_suffix_is_not_one(self) -> None:
        with pytest.raises(SymbolResolutionError):
            SymbolMap.resolve(
                canonical=["EUR_USD"], published=["EURUSD_FORWARD_3M_SETTLED"]
            )


class TestExplicitSuffix:
    def test_it_switches_inference_off(self) -> None:
        """The point of setting it: no cleverness runs, so no cleverness can be
        wrong in a way that only shows up on a live account."""
        symbols = SymbolMap.resolve(
            canonical=["EUR_USD"], published=["EURUSD", "EURUSDm"], suffix="m"
        )
        assert symbols.to_venue("EUR_USD") == "EURUSDm"

    def test_an_explicit_suffix_that_does_not_exist_fails_loudly(self) -> None:
        with pytest.raises(SymbolResolutionError, match="EURUSDz"):
            SymbolMap.resolve(
                canonical=["EUR_USD"], published=["EURUSD", "EURUSDm"], suffix="z"
            )

    def test_an_empty_suffix_is_not_the_same_as_none(self) -> None:
        """`suffix=""` means 'exactly these names'; `None` means 'work it out'."""
        with pytest.raises(SymbolResolutionError):
            SymbolMap.resolve(canonical=["EUR_USD"], published=["EURUSDm"], suffix="")


class TestOverrides:
    def test_an_override_wins_over_every_rule(self) -> None:
        symbols = SymbolMap.resolve(
            canonical=["EUR_USD", "GBP_USD"],
            published=["EURUSD", "GBPUSD", "EUR_USD_SPOT"],
            overrides={"EUR_USD": "EUR_USD_SPOT"},
        )
        assert symbols.to_venue("EUR_USD") == "EUR_USD_SPOT"
        assert symbols.to_venue("GBP_USD") == "GBPUSD"

    def test_an_override_naming_an_unpublished_symbol_is_rejected(self) -> None:
        """It is trusted absolutely, so a typo would be silent until the first
        order. Cheaper to learn at startup."""
        with pytest.raises(SymbolResolutionError, match="does not publish"):
            SymbolMap.resolve(
                canonical=["EUR_USD"],
                published=["EURUSD"],
                overrides={"EUR_USD": "EURUSD.typo"},
            )


class TestRefusals:
    def test_a_missing_symbol_names_the_near_misses(self) -> None:
        """'EUR_USD is unavailable' sends an operator to support. Naming EURUSDm
        sends them to the config file."""
        with pytest.raises(SymbolResolutionError) as raised:
            SymbolMap.resolve(canonical=["EUR_USD"], published=["EURUSDm"], suffix="")
        assert "EURUSDm" in str(raised.value)

    def test_every_missing_symbol_is_named_at_once(self) -> None:
        """Failing on the first means fixing a universe one restart at a time."""
        with pytest.raises(SymbolResolutionError) as raised:
            SymbolMap.resolve(
                canonical=["EUR_USD", "GBP_USD", "USD_JPY"],
                published=["EURUSD"],
                suffix="",
            )
        message = str(raised.value)
        assert "GBP_USD" in message
        assert "USD_JPY" in message

    def test_an_empty_catalogue_is_a_connection_problem_not_a_naming_one(self) -> None:
        with pytest.raises(SymbolResolutionError, match="no symbols at all"):
            SymbolMap.resolve(canonical=["EUR_USD"], published=[])

    def test_two_canonicals_cannot_share_one_venue_symbol(self) -> None:
        """Both would trade the same contract while risk counted two exposures."""
        with pytest.raises(SymbolResolutionError, match="both map to"):
            SymbolMap({"EUR_USD": "EURUSD", "EUR_USD_ALT": "EURUSD"})

    def test_an_unmapped_symbol_never_falls_back_to_the_canonical_name(self) -> None:
        """The fallback would send a name the venue has been shown not to
        publish — a certain rejection that reads as a broker fault."""
        symbols = SymbolMap.resolve(canonical=["EUR_USD"], published=["EURUSD"])
        with pytest.raises(SymbolResolutionError, match="no venue symbol"):
            symbols.to_venue("XAU_USD")

    def test_an_unknown_venue_name_reads_back_as_none(self) -> None:
        """Positions in symbols we do not manage must not stop us reading the
        ones we do."""
        symbols = SymbolMap.resolve(canonical=["EUR_USD"], published=["EURUSD"])
        assert symbols.to_canonical("SOMETHING_ELSE") is None


# ── The adapter, driven through a module double ─────────────────────────────


class FakeSymbol:
    def __init__(self, name: str) -> None:
        self.name = name


class FakeInfo:
    """What ``symbol_info`` returns: contract specs plus the currency pair."""

    def __init__(
        self,
        *,
        contract: str = "100000",
        step: str = "0.01",
        minimum: str = "0.01",
        maximum: str = "200",
        base: str = "EUR",
        profit: str = "USD",
    ) -> None:
        self.trade_contract_size = contract
        self.volume_step = step
        self.volume_min = minimum
        self.volume_max = maximum
        self.currency_base = base
        self.currency_profit = profit


class FakeMt5:
    """Enough of the MT5 module to drive symbol resolution.

    Records the symbol names it was asked about, which is the assertion that
    matters: the adapter must send the venue's spelling, not the domain's.
    """

    TRADE_ACTION_DEAL = 1
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    ORDER_FILLING_IOC = 2

    def __init__(self, published: list[str], info: FakeInfo | None = None) -> None:
        self._published = published
        self._info = info or FakeInfo()
        self.asked: list[str] = []

    def symbols_get(self) -> list[FakeSymbol]:
        return [FakeSymbol(name) for name in self._published]

    def symbol_info(self, symbol: str) -> FakeInfo | None:
        self.asked.append(symbol)
        return self._info if symbol in self._published else None

    def symbol_info_tick(self, symbol: str) -> Any:
        self.asked.append(symbol)
        return None


def broker(published: list[str], **kwargs: Any) -> Any:
    from apex.adapters.brokers.mt5 import Mt5Broker

    module = FakeMt5(published, info=kwargs.pop("info", None))
    adapter = Mt5Broker(
        login=1,
        password="never-logged",
        clock=CLOCK,
        server="Exness-MT5Trial8",
        registry=REGISTRY,
        module=module,
        **kwargs,
    )
    return adapter, module


class TestAdapterUsesTheMap:
    async def test_it_resolves_against_what_the_terminal_publishes(self) -> None:
        adapter, _ = broker(["EURUSDm", "GBPUSDm"], symbols=["EUR_USD", "GBP_USD"])
        symbols = await adapter.refresh_symbols()
        assert symbols.to_venue("EUR_USD") == "EURUSDm"

    async def test_specs_are_requested_by_the_venue_name(self) -> None:
        """The whole point. EUR_USD reaches an Exness account as EURUSDm or not
        at all."""
        adapter, module = broker(["EURUSDm"], symbols=["EUR_USD"])
        await adapter.refresh_symbols()
        await adapter._spec(EURUSD)
        assert module.asked == ["EURUSDm"]

    async def test_using_the_adapter_before_resolving_refuses(self) -> None:
        """Rather than falling back to the canonical name and blaming the venue."""
        adapter, _ = broker(["EURUSDm"], symbols=["EUR_USD"])
        with pytest.raises(SymbolResolutionError, match="not been resolved"):
            await adapter._spec(EURUSD)

    async def test_only_the_engines_own_universe_has_to_exist(self) -> None:
        """An account without silver must still start a majors-only engine."""
        adapter, _ = broker(["EURUSDm", "GBPUSDm"], symbols=["EUR_USD"])
        symbols = await adapter.refresh_symbols()
        assert len(symbols) == 1

    async def test_positions_are_read_back_through_the_map(self) -> None:
        adapter, module = broker(["EURUSDm"], symbols=["EUR_USD"])
        await adapter.refresh_symbols()

        class FakePosition:
            ticket = 55
            symbol = "EURUSDm"
            type = 0
            volume = 0.10
            price_open = 1.09500
            time = 1_760_000_000
            sl = 0.0
            tp = 0.0

        module.positions_get = lambda: [FakePosition()]
        positions = await adapter.positions()
        assert len(positions) == 1
        assert positions[0].instrument.symbol == "EUR_USD"
        # 0.10 lots at a contract size of 100,000.
        assert positions[0].quantity == Decimal("10000.00")


class TestContractVerification:
    async def test_a_mismatched_quote_currency_is_refused(self) -> None:
        """The check that actually stops the BTCUSD/BTCUSDT mistake: the names
        are one character apart, but the contracts settle in different money."""
        adapter, _ = broker(
            ["BTCUSDT"],
            symbols=["BTC_USD"],
            info=FakeInfo(contract="1", base="BTC", profit="USDT"),
        )
        await adapter.refresh_symbols()
        with pytest.raises(SymbolResolutionError, match="BTC/USDT"):
            await adapter._spec(BTCUSD)

    async def test_a_matching_pair_passes(self) -> None:
        adapter, _ = broker(["EURUSDm"], symbols=["EUR_USD"])
        await adapter.refresh_symbols()
        spec = await adapter._spec(EURUSD)
        assert spec.contract_size == Decimal(100_000)
        assert spec.lot_step == Decimal("0.01")
        assert spec.min_lots == Decimal("0.01")
        assert spec.max_lots == Decimal(200)

    async def test_unreported_currencies_do_not_block_trading(self) -> None:
        """Not every server build populates them, and refusing to trade over a
        missing string is a worse failure than the one being guarded against."""
        adapter, _ = broker(
            ["EURUSDm"], symbols=["EUR_USD"], info=FakeInfo(base="", profit="")
        )
        await adapter.refresh_symbols()
        spec = await adapter._spec(EURUSD)
        assert spec.contract_size == Decimal(100_000)
