"""Optional currency conversion for display only.

Pay statistics are always computed in the postings' local currency, so they stay
traceable to the ads. If the user asks for another currency (or has one saved as a
preference), the brief adds a converted view using these static reference rates,
clearly labelled. Override them with SCOUT_FX_RATES='{"INR": 84.1, ...}'
(units of each currency per 1 USD).
"""

from __future__ import annotations

import json
import os
from typing import Optional

RATES_AS_OF = "static reference rates, approximate"
_DEFAULT_PER_USD: dict[str, float] = {
    "USD": 1.0, "EUR": 0.92, "GBP": 0.79, "INR": 85.0, "CAD": 1.38, "AUD": 1.53, "NZD": 1.68,
    "CHF": 0.88, "SGD": 1.34, "BRL": 5.6, "MXN": 18.5, "PLN": 4.0, "ZAR": 18.2, "AED": 3.67,
    "JPY": 150.0,
}


def _rates() -> dict[str, float]:
    rates = dict(_DEFAULT_PER_USD)
    raw = os.getenv("SCOUT_FX_RATES")
    if raw:
        try:
            rates.update({k.upper(): float(v) for k, v in json.loads(raw).items()})
        except (ValueError, AttributeError):
            pass
    return rates


def rate(from_ccy: str, to_ccy: str) -> Optional[float]:
    """How many `to_ccy` one unit of `from_ccy` buys, or None if unknown."""
    rates = _rates()
    f, t = from_ccy.upper(), to_ccy.upper()
    if f not in rates or t not in rates:
        return None
    return rates[t] / rates[f]


def convert(amount: Optional[float], from_ccy: str, to_ccy: str) -> Optional[float]:
    r = rate(from_ccy, to_ccy)
    return None if amount is None or r is None else round(amount * r)
