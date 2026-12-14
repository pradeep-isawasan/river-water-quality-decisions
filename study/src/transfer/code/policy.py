"""Convert estimated risks into simulated review decisions for the additional rivers.

The caller passes one year of scores. First choose records under each rule and then compare
rankings while holding group workloads fixed. Each output row still represents one upcoming
visit, with separate columns indicating which rules selected it.

The transfer analysis passes 14 annual reviews explicitly. Every simulated review uses one
place regardless of the eventual laboratory result.
"""

from models import (
    np,
    pd,
    Path,
    sys,
    sklearn,
    hashlib,
    json,
    platform,
    EXPECTED,
    SEED,
    LIMIT,
    load,
    pairs,
    score,
    tune,
    solve,
    tie,
    sha,
    threadpool_limits,
)
from itertools import product, combinations
from sklearn.metrics import roc_auc_score, average_precision_score
import scipy

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "tables"
C = ROOT / "checks"
T.mkdir(exist_ok=True)
C.mkdir(exist_ok=True)
P = ["fixed", "equal", "priority", "history", "concentration"]
R = ["history", "priority", "concentration"]
Y = [2024, 2025]


def save(data, name, sub=T):
    """Write a CSV with consistent numeric precision and calendar dates."""
    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)
    data.to_csv(
        sub / (name + ".csv"), index=False, float_format="%.12g", date_format="%Y-%m-%d"
    )


def write(obj, name):
    """Save a JSON record of the calculation or verification checks."""
    (C / (name + ".json")).write_text(
        json.dumps(
            obj, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)
        )
        + "\n"
    )


def count(z):
    """Count flagged records by adding their zero or one indicators."""
    return int(np.asarray(z).sum())


def ratio(n, d):
    """Return a missing value when the denominator is zero."""
    return n / d if d else np.nan


def history_fields(d, v):
    """Build each station's past exceedance rates and recent history indicators."""
    # Include the last released visit, exclude the target and everything later.
    a = []
    for station, g in d.groupby("station"):
        rows = g.index.to_numpy()
        highs = v[rows, :2] > LIMIT
        # The first 18 visits span the three years before evaluation. Each of the next 12
        # visits uses only its own preceding observations.
        for pos in range(18, 30):
            b = highs[:pos]
            joint = b.any(axis=1)
            r = dict(
                station=station,
                target_date=d.loc[rows[pos], "date"],
                clear3=int(not joint[-3:].any()),
                clear6=int(not joint[-6:].any()),
                first_record=int(not joint.any()),
                prior_nh=int(b[-1, 0]),
                prior_ss=int(b[-1, 1]),
            )
            # Index the newest reading at zero. An observation h visits earlier carries half
            # as much weight as the newest one.
            for h in [3, 6, 12]:
                r["rate" + str(h)] = np.average(
                    joint, weights=2.0 ** (-np.arange(len(joint))[::-1] / h)
                )
            a.append(r)
    return pd.DataFrame(a)


def alloc(q, budget=60, weight=3, floor=2, half=6, seed=SEED, placeholder="base", pools="year"):
    """Add selection flags for four review rules to a copy of the annual score table."""
    # Use only realised scores on their release day and prior-only values at other slots.
    q = q.copy()
    keys = [tie(yr, s, i, seed) for yr, s, i in zip(q.year, q.station, q["round"])]
    q["tiebreak"] = np.argsort(np.argsort(keys))
    q["history_score"] = q["rate" + str(half)]
    prob = {
        "priority": "logit",
        "equal": "logit",
        "history": "history_score",
        "concentration": "ridge",
    }
    for name in prob:
        q[name] = 0
    parts = q.groupby("round") if pools == "round" else [(0, q)]
    for _, a in parts:
        g = a.reset_index(drop=True)
        k = budget // 6 if pools == "round" else budget
        limits = {b: floor for b in g.basin.unique()}
        for name, col in prob.items():
            # The two logistic rules share the same predictions. Only the extra priority given
            # to a possible transition differs between them.
            w = 1 if name == "equal" else weight
            s = g[col].to_numpy() * (1 + (w - 1) * (1 - g.prior_high.to_numpy()))
            # Every high reading receives one unit of value. A transition earns w minus one
            # extra units. The annual estimates stand in for scores that have yet to arrive.
            fut = (g[placeholder + "_high"] + (w - 1) * g[placeholder + "_new"]).to_numpy()
            flag = solve(g[["basin", "release"]], k, limits, s, fut, g.tiebreak.to_numpy())
            q.loc[a.index, name] = flag
            assert flag.sum() == k and pd.Series(flag).groupby(g.basin).sum().min() >= floor
    return q


def rematch(a):
    """Keep the number of places per group fixed and change which score ranks the records."""
    # The inherited quotas are diagnostics, not standalone deployable policies.
    a = a.copy()
    by = ["release", "basin", "prior_high"]
    x = a.groupby(by, sort=True)
    a["cohort_size"] = x.high.transform("size")
    a["cohort_events"] = x.high.transform("sum")
    for sched in R:
        a[sched + "_n"] = x[sched].transform("sum")
    for model, col in zip(R, ["history_score", "logit", "ridge"]):
        rank = (
            a.sort_values([col, "tiebreak"], ascending=[False, True])
            .groupby(by)
            .cumcount()
            .reindex(a.index)
        )
        for sched in R:
            # Ranks start at zero. A group with two places selects ranks zero and one under
            # each method, even when those ranks belong to different stations.
            z = (rank < a[sched + "_n"]).astype(int)
            a[sched + "__" + model] = z
            assert z.sum() == a[sched].sum()
            if sched == model:
                assert np.array_equal(z, a[sched])
    return a


def totals(a, f):
    """Report workload, coverage, hits and misses for selection column f."""
    b = a[a[f] == 1]
    n = len(b)
    trans = count(b.new)
    other = count(b.other)
    # Yield uses reviewed visits as the denominator. Recall asks what fraction of all observed
    # events appeared on the shortlist.
    within = count(b.prior_high == 0)
    high = count(b.high)
    return dict(
        slots=len(a),
        reviews=n,
        stations=b.station.nunique(),
        basins=b.basin.nunique(),
        after_within=within,
        transitions=trans,
        other_high=other,
        all_high=high,
        transitions_possible=count(a.new),
        other_possible=count(a.other),
        high_possible=count(a.high),
        transitions_missed=count(a.new) - trans,
        other_missed=count(a.other) - other,
        all_high_missed=count(a.high) - high,
        non_high_reviewed=n - high,
        yield_among_prior_within=ratio(trans, within),
        transition_recall=ratio(trans, count(a.new)),
        overall_yield=ratio(high, n),
        overall_recall=ratio(high, count(a.high)),
        after_six=count(b.clear6),
        after_six_hits=count(b.clear6 * b.high),
        ammonia_high=count(b.nh_high),
        solids_high=count(b.ss_high),
        both_high=count(b.ss_high * b.nh_high),
    )


def periods(a):
    """Yield both years together and then each evaluation year separately."""
    yield "both", a
    for year in Y:
        yield str(year), a[a.year == year]
