import numpy as np
import pandas as pd


## starting bins: quantile edges for numbers, merged small groups for categories
def _initial_edges(s, max_bins):
    inner = np.unique(np.nanquantile(s, np.linspace(0, 1, max_bins + 1)[1:-1]))
    inner = inner[inner < np.nanmax(s)]
    return np.concatenate([[-np.inf], inner, [np.inf]])


def _bin_numeric(s, edges):
    return pd.cut(s, bins=edges, right=True, include_lowest=True).astype(str).where(s.notna(), "Missing")


def _bin_categorical(s, small_groups):
    s = s.astype(str).where(s.notna(), "Missing")
    return s.where(~s.isin(small_groups), "Other (small)")


## WoE table: ln(%good / %bad) per bin, IV = sum of (%good − %bad) × WoE
def woe_table(bins, y):
    t = pd.DataFrame({"bin": bins.values, "bad": y.values}).groupby("bin", observed=True)["bad"].agg(["size", "sum"])
    t.columns = ["loans", "bads"]
    t["goods"] = t["loans"] - t["bads"]
    t["bad_rate"] = t["bads"] / t["loans"]
    pct_good = (t["goods"] + 0.5) / (t["goods"].sum() + 0.5)
    pct_bad = (t["bads"] + 0.5) / (t["bads"].sum() + 0.5)
    t["woe"] = np.log(pct_good / pct_bad)
    t["iv"] = (pct_good - pct_bad) * t["woe"]
    return t


## merge neighbouring numeric bins until bad rate moves in one direction (monotonic)
def _make_monotonic(s, y, edges, min_share):
    while len(edges) > 2:
        bins = pd.cut(s, bins=edges, right=True, include_lowest=True)
        stats = pd.DataFrame({"bin": bins, "y": y}).dropna().groupby("bin", observed=False)["y"].agg(["mean", "size"])
        rates, sizes = stats["mean"].values, stats["size"].values
        trend = np.sign(np.corrcoef(np.arange(len(rates)), np.nan_to_num(rates))[0, 1]) or 1
        small = np.where(sizes < min_share * len(s))[0]
        breaks = np.where(np.diff(rates) * trend < 0)[0]
        if len(small):
            i = small[0]
            drop = i if i > 0 else 1
        elif len(breaks):
            drop = breaks[0] + 1
        else:
            break
        edges = np.delete(edges, drop)
    return edges


## fit bins on TRAIN only, store them so test is binned the same way
class WoEBinner:
    def __init__(self, max_bins = 10, min_share = 0.05):
        self.max_bins = max_bins
        self.min_share = min_share
        self.specs = {}

    def fit(self, df, cols, y):
        for col in cols:
            s = df[col]
            if pd.api.types.is_numeric_dtype(s):
                edges = _make_monotonic(s, y, _initial_edges(s, self.max_bins), self.min_share)
                bins = _bin_numeric(s, edges)
                spec = {"type": "num", "edges": edges}
            else:
                share = s.astype(str).value_counts(normalize=True)
                small = list(share[share < self.min_share].index)
                bins = _bin_categorical(s, small)
                spec = {"type": "cat", "small": small}
            spec["table"] = woe_table(bins, y)
            self.specs[col] = spec
        return self

    def _bins(self, df, col):
        spec = self.specs[col]
        if spec["type"] == "num":
            return _bin_numeric(df[col], spec["edges"])
        return _bin_categorical(df[col], spec["small"])

    def transform(self, df, cols):
        out = pd.DataFrame(index=df.index)
        for col in cols:
            woe = self.specs[col]["table"]["woe"]
            out[col] = self._bins(df, col).map(woe).fillna(0.0).astype(float)
        return out

    def iv_summary(self):
        rows = [{"variable": c, "iv": s["table"]["iv"].sum(), "bins": len(s["table"])} for c, s in self.specs.items()]
        iv = pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)
        iv["strength"] = pd.cut(iv["iv"], [-np.inf, 0.02, 0.1, 0.3, 0.5, np.inf],
                                labels=["useless", "weak", "medium", "strong", "check leakage"])
        return iv