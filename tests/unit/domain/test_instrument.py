"""Tests for contract specifications and the instrument registry."""

from __future__ import annotations

from decimal import ROUND_DOWN, ROUND_UP, Decimal

import pytest

from apex.domain.instrument import (
    Instrument,
    InstrumentRegistry,
    default_registry,
    equity,
)
from apex.domain.money import Money
from apex.domain.types import AssetClass
from apex.errors import InvalidInstrumentError


def _instrument(**overrides: object) -> Instrument:
    defaults: dict[str, object] = {
        "symbol": "TST_USD",
        "asset_class": AssetClass.FOREX,
        "base_currency": "TST",
        "quote_currency": "USD",
        "tick_size": Decimal("0.00001"),
        "quantity_step": Decimal(1),
        "min_quantity": Decimal(1),
    }
    defaults.update(overrides)
    return Instrument(**defaults)  # type: ignore[arg-type]


class TestInstrumentValidation:
    def test_rejects_a_minimum_that_is_not_on_the_step_grid(self) -> None:
        """The smallest legal order would be rejected by the venue every time."""
        with pytest.raises(InvalidInstrumentError, match="not a multiple of"):
            _instrument(min_quantity=Decimal("1.5"), quantity_step=Decimal(1))

    def test_rejects_a_maximum_below_the_minimum(self) -> None:
        with pytest.raises(InvalidInstrumentError, match="no order size would be valid"):
            _instrument(min_quantity=Decimal(100), max_quantity=Decimal(10))

    def test_rejects_identical_base_and_quote_currency(self) -> None:
        with pytest.raises(InvalidInstrumentError, match="identical base and quote"):
            _instrument(base_currency="USD", quote_currency="USD")

    def test_rejects_a_pip_smaller_than_a_tick(self) -> None:
        """One of the two is misconfigured, and every pip-denominated risk figure is wrong."""
        with pytest.raises(InvalidInstrumentError, match="smaller than tick_size"):
            _instrument(tick_size=Decimal("0.001"), pip_size=Decimal("0.0001"))

    @pytest.mark.parametrize("value", [Decimal(0), Decimal("-0.01")])
    def test_rejects_non_positive_tick_size(self, value: Decimal) -> None:
        with pytest.raises(InvalidInstrumentError, match="must be positive"):
            _instrument(tick_size=value)

    def test_rejects_a_symbol_with_spaces(self) -> None:
        with pytest.raises(InvalidInstrumentError, match="not a valid identifier"):
            _instrument(symbol="EUR USD")

    def test_normalises_symbol_and_currency_case(self) -> None:
        inst = _instrument(symbol="eur_usd", base_currency="eur", quote_currency="usd")
        assert (inst.symbol, inst.base_currency, inst.quote_currency) == (
            "EUR_USD",
            "EUR",
            "USD",
        )

    def test_is_hashable_so_it_can_key_a_dict(self) -> None:
        assert len({_instrument(), _instrument()}) == 1


class TestPriceHandling:
    def test_derives_display_precision_from_tick_size(self, eurusd: Instrument) -> None:
        assert eurusd.price_precision == 5

    def test_jpy_pairs_carry_three_decimals(self, usdjpy: Instrument) -> None:
        assert usdjpy.price_precision == 3

    def test_snaps_a_price_to_the_tick_grid(self, eurusd: Instrument) -> None:
        assert eurusd.round_price(Decimal("1.1000473")) == Decimal("1.10005")

    def test_rounding_direction_is_the_callers_choice(self, eurusd: Instrument) -> None:
        """A protective stop rounds away from entry so rounding never tightens it."""
        raw = Decimal("1.100041")
        assert eurusd.round_price(raw, rounding=ROUND_DOWN) == Decimal("1.10004")
        assert eurusd.round_price(raw, rounding=ROUND_UP) == Decimal("1.10005")

    def test_rejects_a_sub_tick_price(self, eurusd: Instrument) -> None:
        assert not eurusd.is_valid_price(Decimal("1.100051"))

    def test_rejects_a_non_positive_price(self, eurusd: Instrument) -> None:
        assert not eurusd.is_valid_price(Decimal(0))


class TestQuantityHandling:
    def test_quantity_always_rounds_down(self, btc: Instrument) -> None:
        """Rounding up would risk more than the risk manager authorised."""
        assert btc.round_quantity(Decimal("0.123459")) == Decimal("0.12345")

    def test_rounding_below_the_minimum_produces_an_untradeable_size(
        self, btc: Instrument
    ) -> None:
        """Correct outcome: 'too small to trade' must not become a live position."""
        rounded = btc.round_quantity(Decimal("0.000009"))
        assert rounded == Decimal("0.00000")
        assert not btc.is_tradeable_quantity(rounded)

    def test_accepts_a_valid_size(self, eurusd: Instrument) -> None:
        assert eurusd.is_tradeable_quantity(Decimal(10_000))

    def test_rejects_a_size_below_the_minimum(self, btc: Instrument) -> None:
        assert not btc.is_tradeable_quantity(Decimal("0.00001"))

    def test_rejects_a_size_above_the_maximum(self, btc: Instrument) -> None:
        assert not btc.is_tradeable_quantity(Decimal(1000))

    def test_rejects_a_size_off_the_step_grid(self, eurusd: Instrument) -> None:
        assert not eurusd.is_tradeable_quantity(Decimal("1000.5"))


class TestValueArithmetic:
    def test_value_is_returned_in_the_quote_currency_not_the_account_currency(
        self, usdjpy: Instrument
    ) -> None:
        """Conversion needs a live rate, so the domain refuses to guess one."""
        value = usdjpy.quote_value(Decimal("0.50"), Decimal(10_000))
        assert value == Money(Decimal(5000), "JPY")

    def test_a_ten_pip_move_on_ten_thousand_units_is_ten_quote_units(
        self, eurusd: Instrument
    ) -> None:
        move = eurusd.from_pips(Decimal(10))
        assert eurusd.quote_value(move, Decimal(10_000)) == Money(Decimal("10.0000"), "USD")

    def test_an_adverse_move_yields_a_negative_value(self, eurusd: Instrument) -> None:
        assert eurusd.quote_value(Decimal("-0.0010"), Decimal(10_000)).amount < 0

    def test_pips_converts_a_price_distance(self, eurusd: Instrument) -> None:
        assert eurusd.pips(Decimal("0.0025")) == Decimal(25)

    def test_jpy_pips_use_the_two_decimal_convention(self, usdjpy: Instrument) -> None:
        assert usdjpy.pips(Decimal("0.25")) == Decimal(25)

    def test_equities_have_no_pip_convention_and_say_so(self, aapl: Instrument) -> None:
        with pytest.raises(InvalidInstrumentError, match="no pip convention"):
            aapl.pips(Decimal("1.50"))

    def test_from_pips_round_trips(self, eurusd: Instrument) -> None:
        assert eurusd.pips(eurusd.from_pips(Decimal(30))) == Decimal(30)


class TestDefaultRegistry:
    def test_jpy_pairs_get_three_decimal_ticks_and_two_decimal_pips(self) -> None:
        """Derived from the quote currency, so a new JPY cross cannot be added at the wrong scale.

        Hardcoding these per instrument is what mis-sized every JPY position in
        the previous system.
        """
        registry = default_registry()
        for symbol in ("USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY"):
            instrument = registry.get(symbol)
            assert instrument.tick_size == Decimal("0.001"), symbol
            assert instrument.pip_size == Decimal("0.01"), symbol
            assert instrument.is_jpy_quoted, symbol

    def test_non_jpy_pairs_get_five_decimal_ticks(self) -> None:
        registry = default_registry()
        for symbol in ("EUR_USD", "GBP_USD", "AUD_USD", "EUR_GBP"):
            instrument = registry.get(symbol)
            assert instrument.tick_size == Decimal("0.00001"), symbol
            assert instrument.pip_size == Decimal("0.0001"), symbol

    def test_crypto_allows_fractional_quantities(self) -> None:
        """Sizing that assumes whole units silently rounds a valid position to zero."""
        btc = default_registry().get("BTC_USD")
        assert btc.quantity_step < Decimal(1)
        assert btc.min_quantity < Decimal(1)

    def test_contains_no_equities_because_the_screener_discovers_them(self) -> None:
        assert default_registry().by_asset_class(AssetClass.STOCK) == []

    def test_every_seeded_instrument_is_internally_consistent(self) -> None:
        """Construction validates; this proves the whole seed table passes it."""
        registry = default_registry()
        assert len(registry) > 0
        for symbol in registry.symbols():
            assert registry.get(symbol).symbol == symbol


class TestRegistry:
    def test_unknown_symbol_raises_rather_than_guessing(self) -> None:
        """A guessed tick size produces orders the venue rejects — or accepts at the wrong size."""
        with pytest.raises(InvalidInstrumentError, match="does not guess"):
            InstrumentRegistry().get("NOPE")

    def test_find_returns_none_for_unknown(self) -> None:
        assert InstrumentRegistry().find("NOPE") is None

    def test_lookup_is_case_insensitive(self, registry: InstrumentRegistry) -> None:
        assert registry.get("eur_usd").symbol == "EUR_USD"

    def test_broker_data_overwrites_the_seeded_default(self, registry: InstrumentRegistry) -> None:
        """Venues change minimums; a stale local table produces confusing rejections."""
        updated = _instrument(symbol="EUR_USD", min_quantity=Decimal(1000))
        registry.register(updated)
        assert registry.get("EUR_USD").min_quantity == Decimal(1000)

    def test_conflicting_registration_can_be_made_an_error(
        self, registry: InstrumentRegistry
    ) -> None:
        with pytest.raises(InvalidInstrumentError, match="conflicting specifications"):
            registry.register(_instrument(symbol="EUR_USD"), replace=False)

    def test_identical_re_registration_is_allowed_when_replace_is_off(self) -> None:
        registry = InstrumentRegistry([_instrument()])
        registry.register(_instrument(), replace=False)
        assert len(registry) == 1

    def test_membership_check(self, registry: InstrumentRegistry) -> None:
        assert "EUR_USD" in registry
        assert "NOPE" not in registry

    def test_by_asset_class_is_sorted(self, registry: InstrumentRegistry) -> None:
        symbols = [i.symbol for i in registry.by_asset_class(AssetClass.FOREX)]
        assert symbols == sorted(symbols)


class TestEquityFactory:
    def test_trades_whole_shares_only(self, aapl: Instrument) -> None:
        """Fractional shares are market-order-only at most brokers, which makes stops unreliable."""
        assert aapl.quantity_step == Decimal(1)
        assert aapl.min_quantity == Decimal(1)

    def test_defaults_to_a_penny_tick(self, aapl: Instrument) -> None:
        assert aapl.tick_size == Decimal("0.01")

    def test_sub_dollar_stocks_can_declare_a_finer_tick(self) -> None:
        """Reg NMS Rule 612 quotes sub-dollar equities in 0.0001 increments."""
        penny = equity("XYZ", tick_size="0.0001")
        assert penny.price_precision == 4

    def test_handles_a_dotted_ticker(self) -> None:
        assert equity("BRK.B").symbol == "BRK.B"

    def test_can_be_marked_hard_to_borrow(self) -> None:
        assert not equity("XYZ", shortable=False).shortable

    def test_has_no_pip_convention(self, aapl: Instrument) -> None:
        assert aapl.pip_size is None

    def test_is_classified_as_able_to_gap(self, aapl: Instrument) -> None:
        assert aapl.asset_class.can_gap
