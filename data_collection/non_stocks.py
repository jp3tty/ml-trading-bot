"""Tickers in the training data that aren't operating companies.

The live watchlist's fund filter (alpaca_trading._FUND_NAME_RE) reads names, so
it misses ETFs without "ETF" in the name and all closed-end funds. The bot is
meant to trade company stocks, so walk_forward.py --exclude-funds drops these.
Compiled by hand from exchange listing names on 2026-12-28; may not be complete.
"""

ETFS = """
AGGY CANE CPER EMLP EPS FETH FXF GDE NTSI NTSX USFR UUP VSS WCBR WEAT WTAI WTRE
""".split()

CLOSED_END_FUNDS = """
ACP ADX AEF AGD AIO ASG ASGI BCV BFK BSTZ BXMX BYM CCD EOD EOI EOS ERC GNT GOF
HYT JFR JHI JHS JPC JQC JRI MUA NMAI PCM PCQ PFN QQQX RQI SCD UTF UTG VBF VLT
VVR WIW
""".split()

PREFERREDS_AND_NOTES = ['ACGLO', 'RZC']   # Arch Capital preferred, RGA debentures

NON_STOCKS = frozenset(ETFS + CLOSED_END_FUNDS + PREFERREDS_AND_NOTES)
