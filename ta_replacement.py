"""
ta_replacement.py — Drop-in for the broken 'ta' library.
Pure numpy/pandas. No pip install. Matches exact API used across all files.

Replace ALL imports like:
    from ta.trend import ADXIndicator
    from ta.volatility import AverageTrueRange
    from ta.momentum import RSIIndicator
With a single:
    from ta_replacement import ADXIndicator, AverageTrueRange, RSIIndicator
"""
import numpy as np
import pandas as pd


class AverageTrueRange:
    def __init__(self, high, low, close, window=14, **kwargs):
        h = high.astype(float).values
        l = low.astype(float).values
        c = close.astype(float).values
        n = len(c)
        tr = np.zeros(n)
        tr[0] = h[0] - l[0]
        for i in range(1, n):
            tr[i] = max(h[i] - l[i], abs(h[i] - c[i-1]), abs(l[i] - c[i-1]))
        atr = np.zeros(n)
        atr[window - 1] = tr[:window].mean()
        for i in range(window, n):
            atr[i] = (atr[i-1] * (window - 1) + tr[i]) / window
        self._atr = pd.Series(atr, index=close.index)

    def average_true_range(self):
        return self._atr


class ADXIndicator:
    """Wilder-smoothed ADX/DI+/DI-. Fixes the ta library bug returning 0.0."""
    def __init__(self, high, low, close, window=14, **kwargs):
        h = high.astype(float).values
        l = low.astype(float).values
        c = close.astype(float).values
        n = len(c)
        tr = np.zeros(n); pdm = np.zeros(n); ndm = np.zeros(n)
        for i in range(1, n):
            tr[i] = max(h[i]-l[i], abs(h[i]-c[i-1]), abs(l[i]-c[i-1]))
            up = h[i]-h[i-1]; dn = l[i-1]-l[i]
            pdm[i] = up if (up > dn and up > 0) else 0.0
            ndm[i] = dn if (dn > up and dn > 0) else 0.0
        s_tr = np.zeros(n); s_pdm = np.zeros(n); s_ndm = np.zeros(n)
        s_tr[window] = tr[1:window+1].sum()
        s_pdm[window] = pdm[1:window+1].sum()
        s_ndm[window] = ndm[1:window+1].sum()
        for i in range(window+1, n):
            s_tr[i]  = s_tr[i-1]  - s_tr[i-1]/window  + tr[i]
            s_pdm[i] = s_pdm[i-1] - s_pdm[i-1]/window + pdm[i]
            s_ndm[i] = s_ndm[i-1] - s_ndm[i-1]/window + ndm[i]
        with np.errstate(invalid='ignore', divide='ignore'):
            pdi = np.where(s_tr > 0, 100.0*s_pdm/s_tr, 0.0)
            ndi = np.where(s_tr > 0, 100.0*s_ndm/s_tr, 0.0)
            denom = pdi + ndi
            dx = np.where(denom > 0, 100.0*np.abs(pdi-ndi)/denom, 0.0)
        adx = np.zeros(n)
        start = 2 * window
        if start < n:
            adx[start] = dx[window:start+1].mean()
            for i in range(start+1, n):
                adx[i] = (adx[i-1]*(window-1) + dx[i]) / window
        self._adx = pd.Series(adx, index=close.index)
        self._pdi = pd.Series(pdi, index=close.index)
        self._ndi = pd.Series(ndi, index=close.index)

    def adx(self): return self._adx
    def adx_pos(self): return self._pdi
    def adx_neg(self): return self._ndi


class RSIIndicator:
    """Wilder-smoothed RSI — matches MT5/TradingView exactly."""
    def __init__(self, close, window=14, **kwargs):
        c = close.astype(float)
        delta = c.diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        avg_gain = gain.ewm(alpha=1.0/window, min_periods=window, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1.0/window, min_periods=window, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, 1e-10)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        rsi[avg_loss == 0] = 100.0
        self._rsi = rsi

    def rsi(self): return self._rsi
