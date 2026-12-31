"""Statistics of a model against observations, as used by AeroCom (Gliss et al., 2021)."""
import numpy as np


def stats(model, obs):
    """Normalized mean bias (%), Pearson R, share within a factor of 2 (%) and count of valid pairs."""
    model, obs = np.asarray(model, float), np.asarray(obs, float)
    ok = np.isfinite(model) & np.isfinite(obs) & (obs > 0)
    m, o = model[ok], obs[ok]
    if m.size < 3:
        return dict(n=m.size, nmb=np.nan, r=np.nan, fac2=np.nan)
    return dict(n=m.size, nmb=100 * (m - o).sum() / o.sum(), r=np.corrcoef(m, o)[0, 1],
                fac2=100 * np.mean((m >= o / 2) & (m <= o * 2)))


def stats_text(s):
    return "N = %d\nNMB = %+.0f%%\nR = %.2f\nwithin ×2: %.0f%%" % (s["n"], s["nmb"], s["r"], s["fac2"])
