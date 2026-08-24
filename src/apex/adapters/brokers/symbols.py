"""Canonical ↔ venue symbol translation.

The domain names an instrument once, canonically: ``EUR_USD``, ``XAU_USD``,
``BTC_USD``. Venues do not agree with that and do not agree with each other.
MT5 brokers strip the separator and then append an account-type suffix, so the
same euro contract is ``EURUSD`` on one Exness account, ``EURUSDm`` on another
and ``EURUSD.raw`` on a third — and the suffix is not decoration, it selects a
*different contract* with a different contract size.

Sending the wrong name is the safe failure: the venue does not know it and the
order is refused. Sending a name that happens to exist is the dangerous one, and
this module exists because those two outcomes are one character apart. ``BTCUSD``
and ``BTCUSDT`` differ by a letter and by their quote currency; a rule that
matched loosely would resolve the second when the first was meant, and every
order after that would be accepted, filled and priced in the wrong money.

So the rules here are deliberately grudging:

**Nothing is mapped that the venue did not publish.** The map is built from the
symbol list the terminal actually returns. A canonical symbol with no counterpart
is named at startup, not discovered at submission.

**Ambiguity refuses.** If more than one published name could plausibly be the
match, that is a question for the operator, not a coin toss.

**Inference is a fallback and says so.** An explicit suffix or an explicit
override disables it entirely. When it does run it derives *one* suffix for the
whole account — because that is how MT5 brokers actually work — rather than
matching each symbol independently, which is what would let one stray ``BTCUSDT``
in among correctly-matched majors.

Inference alone is not trusted to be right. The MT5 adapter cross-checks every
resolved symbol's base and quote currency against the instrument's own before
trading it; see :meth:`~apex.adapters.brokers.mt5.Mt5Broker._spec`. That check is
what actually stops the ``BTCUSDT`` mistake, and it is the reason inference is
allowed to exist at all.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Final

from apex.errors import SymbolResolutionError
from apex.infra.logging import get_logger

__all__ = ["SymbolMap", "venue_base"]

log = get_logger(__name__)

MAX_SUFFIX_LENGTH: Final = 6
"""Longest trailing string considered an account-type suffix.

``.raw``, ``.pro``, ``_i``, ``m``, ``z``, ``c``, ``.stp`` all fit. Anything
longer is a different instrument whose name merely starts the same way, and
treating it as a suffix is how ``EUR_USD`` acquires a mapping to a forward.
"""


def venue_base(canonical: str) -> str:
    """The venue spelling of a canonical symbol, before any suffix.

    Separator removed, uppercased. ``EUR_USD`` → ``EURUSD``. This is the only
    transformation applied without evidence, and it is safe because it cannot
    change *which* instrument is named — only how it is punctuated.
    """
    return canonical.replace("_", "").replace("/", "").replace("-", "").upper()


class SymbolMap:
    """A resolved, bidirectional map between canonical and venue symbols.

    Immutable once built. Both directions are stored explicitly rather than one
    being derived by re-running the matching rules, because a map that can
    produce a different answer on the way back than it did on the way out is
    worse than no map: a position opened as ``EURUSDm`` and read back as
    ``EUR_USD`` must round-trip exactly, or reconciliation reports a phantom.
    """

    __slots__ = ("_to_canonical", "_to_venue", "suffix")

    def __init__(self, mapping: Mapping[str, str], *, suffix: str = "") -> None:
        """Build from an explicit canonical → venue mapping.

        Args:
            mapping: Canonical symbol to the venue's exact spelling, case and
                all. MT5 suffixes are frequently lowercase on otherwise
                uppercase names (``EURUSDm``) and some servers are strict.
            suffix: The account-wide suffix, if one was involved. Recorded for
                diagnostics only; nothing is derived from it after construction.

        Raises:
            SymbolResolutionError: if two canonical symbols map to the same
                venue name. That means one of them is wrong, and both would
                trade the same contract while the risk manager counted two
                separate exposures.
        """
        self.suffix = suffix
        self._to_venue: dict[str, str] = {}
        self._to_canonical: dict[str, str] = {}
        for canonical, venue in mapping.items():
            key = canonical.strip().upper()
            existing = self._to_canonical.get(venue.upper())
            if existing is not None and existing != key:
                raise SymbolResolutionError(
                    f"{existing} and {key} both map to the venue symbol {venue!r}. "
                    "One of them is wrong; trading both would open two positions "
                    "in one contract while risk counted two instruments."
                )
            self._to_venue[key] = venue
            self._to_canonical[venue.upper()] = key

    @classmethod
    def resolve(
        cls,
        *,
        canonical: Iterable[str],
        published: Iterable[str],
        suffix: str | None = None,
        overrides: Mapping[str, str] | None = None,
    ) -> SymbolMap:
        """Match canonical symbols against the names a venue publishes.

        Args:
            canonical: The symbols this engine intends to trade. Only these are
                resolved — an Exness account publishes thousands of names and
                mapping all of them would turn one typo into a startup that
                takes a second and a half.
            published: Every symbol name the venue reports, in its own spelling.
            suffix: An explicit account-type suffix. When given, inference is
                switched off entirely and each symbol must be published as
                ``base + suffix``. This is what a live deployment should set.
            overrides: Canonical → venue, for names no rule will ever produce.
                Checked against ``published`` like everything else: an override
                naming a symbol the account cannot trade is a typo, and it is
                cheaper to learn that now.

        Returns:
            A map covering every requested symbol.

        Raises:
            SymbolResolutionError: naming *every* unresolved symbol at once,
                with what was found near it. Failing on the first would mean
                fixing a universe one restart at a time.
        """
        wanted = [s.strip().upper() for s in canonical if s.strip()]
        catalogue = {name.upper(): name for name in published if name}
        if not catalogue:
            raise SymbolResolutionError(
                "the venue published no symbols at all. That is a connection or "
                "permissions problem, not a naming one — an empty catalogue would "
                "otherwise be reported as every instrument being unavailable."
            )

        fixed = _validate_overrides(overrides or {}, catalogue)
        remaining = [s for s in wanted if s not in fixed]

        if suffix is not None:
            resolved, missing = _apply_suffix(remaining, catalogue, suffix)
            chosen = suffix
        elif remaining:
            chosen, resolved, missing = _infer_suffix(remaining, catalogue)
        else:
            chosen, resolved, missing = "", {}, []

        if missing:
            raise SymbolResolutionError(_missing_message(missing, catalogue, chosen))

        if suffix is None and chosen:
            # Loud on purpose. Inference got this right in testing and will get
            # it wrong on some account we have not seen; the operator should be
            # able to find the guess in the log and pin it in config.
            log.warning(
                "symbol_suffix_inferred",
                suffix=chosen,
                example=f"{remaining[0]} -> {resolved[remaining[0]]}",
                advice="set broker.symbol_suffix explicitly for live trading",
            )
        return cls({**fixed, **resolved}, suffix=chosen)

    def to_venue(self, canonical: str) -> str:
        """The venue's name for a canonical symbol.

        Raises:
            SymbolResolutionError: if unmapped. Never falls back to the canonical
                name — that is a name this venue has been shown not to publish,
                so sending it is a guaranteed rejection wearing the costume of a
                broker fault.
        """
        key = canonical.strip().upper()
        venue = self._to_venue.get(key)
        if venue is None:
            raise SymbolResolutionError(
                f"{canonical} has no venue symbol on this account. Known: "
                f"{sorted(self._to_venue)}"
            )
        return venue

    def to_canonical(self, venue: str) -> str | None:
        """The canonical symbol for a venue name, or ``None`` if unmapped.

        ``None`` rather than an exception because this runs while reading
        positions, and an account holding one symbol we do not manage must not
        stop us reading the ones we do. The caller logs and skips.
        """
        return self._to_canonical.get(venue.strip().upper())

    def canonical_symbols(self) -> list[str]:
        return sorted(self._to_venue)

    def __len__(self) -> int:
        return len(self._to_venue)

    def __contains__(self, canonical: object) -> bool:
        return isinstance(canonical, str) and canonical.strip().upper() in self._to_venue

    def __repr__(self) -> str:
        return f"SymbolMap({len(self._to_venue)} symbols, suffix={self.suffix!r})"


# ── Matching ────────────────────────────────────────────────────────────────


def _validate_overrides(
    overrides: Mapping[str, str], catalogue: Mapping[str, str]
) -> dict[str, str]:
    """Accept operator-supplied mappings, but only for symbols that exist."""
    resolved: dict[str, str] = {}
    unknown: list[str] = []
    for canonical, venue in overrides.items():
        actual = catalogue.get(venue.strip().upper())
        if actual is None:
            unknown.append(f"{canonical} -> {venue}")
        else:
            resolved[canonical.strip().upper()] = actual
    if unknown:
        raise SymbolResolutionError(
            f"symbol overrides name venue symbols this account does not publish: "
            f"{sorted(unknown)}. Check the spelling in Market Watch — an override "
            "is trusted absolutely, so a typo here is silent until the first order."
        )
    return resolved


def _apply_suffix(
    wanted: list[str], catalogue: Mapping[str, str], suffix: str
) -> tuple[dict[str, str], list[str]]:
    """Resolve every symbol as ``base + suffix``, with no inference."""
    resolved: dict[str, str] = {}
    missing: list[str] = []
    for canonical in wanted:
        actual = catalogue.get((venue_base(canonical) + suffix).upper())
        if actual is None:
            missing.append(canonical)
        else:
            resolved[canonical] = actual
    return resolved, missing


def _infer_suffix(
    wanted: list[str], catalogue: Mapping[str, str]
) -> tuple[str, dict[str, str], list[str]]:
    """Derive one account-wide suffix, preferring the one that explains the most.

    One suffix for the whole account, not one per symbol. That constraint is
    what makes inference defensible: a stray ``BTCUSDT`` sitting beside correctly
    spelled majors cannot win, because the suffix ``T`` explains one symbol while
    ``""`` explains the rest.

    Ties go to the empty suffix — a name published verbatim involves no guessing
    at all, so when both ``EURUSD`` and ``EURUSDm`` are visible the literal one
    is taken.
    """
    coverage: dict[str, dict[str, str]] = {}
    for canonical in wanted:
        base = venue_base(canonical)
        for upper, actual in catalogue.items():
            if not upper.startswith(base):
                continue
            tail = actual[len(base) :]
            if len(tail) > MAX_SUFFIX_LENGTH:
                continue
            coverage.setdefault(tail, {})[canonical] = actual

    if not coverage:
        return "", {}, list(wanted)

    best = max(coverage, key=lambda tail: (len(coverage[tail]), tail == ""))
    resolved = coverage[best]
    return best, resolved, [s for s in wanted if s not in resolved]


def _missing_message(
    missing: list[str], catalogue: Mapping[str, str], suffix: str
) -> str:
    """Explain a failure with the near misses, not just the absence.

    "EUR_USD is unavailable" against an account showing ``EURUSDm`` sends an
    operator to support. "EUR_USD is unavailable; the account publishes EURUSDm"
    sends them to the config file.
    """
    lines = []
    for canonical in sorted(missing):
        base = venue_base(canonical)
        near = sorted(
            actual for upper, actual in catalogue.items() if upper.startswith(base[:3])
        )[:5]
        found = f"; nearby: {near}" if near else "; nothing similar is published"
        lines.append(f"{canonical} (looked for {base + suffix!r}){found}")
    return (
        "these instruments have no symbol on this account: "
        + "; ".join(lines)
        + ". Add them to Market Watch, or map them with broker.symbol_overrides. "
        "Nothing is guessed here — an unmapped symbol would be rejected on every "
        "order and look like a broker fault."
    )
