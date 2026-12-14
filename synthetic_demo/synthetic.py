"""Create an entirely artificial, balanced five-year station roster."""

from datetime import date, timedelta

import numpy as np
import pandas as pd

CHEMISTRY = ["nh3_n_mg_l", "ss_mg_l", "do_mg_l", "bod_mg_l", "cod_mg_l", "ph"]
SEED = 81371
START = 2010
NETWORKS = {"development": 18, "transfer": 9}
ROUNDS = 6


def generate():
    """Generate 810 visits at 27 fictional stations over five years.

    The fixed seed makes the example repeatable. All station characteristics
    and measurements come from the generator, with no external data input.
    """
    rng = np.random.default_rng(SEED)
    rows = []
    for net, count in NETWORKS.items():
        # Give each station a stable baseline and a changing component
        # that carries part of the previous round's effect forward.
        site_effect = rng.normal(0, 0.55, count)
        persistence = np.zeros(count)
        for year in range(START, START + 5):
            for visit in range(ROUNDS):
                # All stations in a basin share this round's weather effect.
                weather = rng.normal(0, 0.48, 3)
                for index in range(count):
                    group = index % 3
                    station = f"sim-{net[0]}-{index + 1:03d}"
                    basin = f"group-{net[0]}-{group + 1}"
                    shift = int(rng.integers(0, 4))
                    day = date(year, 1, 18) + timedelta(days=visit * 59 + shift)
                    persistence[index] = 0.62 * persistence[index] + rng.normal(0, 0.62)
                    effect = persistence[index] + site_effect[index]

                    # Shift the transfer network toward lower ammoniacal nitrogen
                    # and higher suspended solids to test a different mix of risks.
                    ammonia = np.exp(
                        -1.35 + 0.77 * effect + rng.normal(0, 0.53) - 0.4 * (net == "transfer")
                    )
                    solids = np.exp(
                        4.02
                        + 0.48 * effect
                        + weather[group]
                        + rng.normal(0, 0.61)
                        + 0.37 * (net == "transfer")
                    )
                    measures = [
                        ammonia,
                        solids,
                        max(0.2, 7.4 - effect + rng.normal(0, 0.6)),
                        np.exp(0.95 + 0.5 * effect + rng.normal(0, 0.28)),
                        np.exp(3.1 + 0.3 * effect + rng.normal(0, 0.31)),
                        np.clip(7 + rng.normal(0, 0.48), 4, 11),
                    ]
                    values = [f"{v:.4f}" for v in measures]
                    # Imitate a laboratory reporting a value below its limit.
                    if ammonia < 0.08:
                        values[0] = "<0.08"
                    rows.append(
                        dict(
                            network=net,
                            station=station,
                            basin=basin,
                            date=day.isoformat(),
                            **dict(zip(CHEMISTRY, values)),
                        )
                    )
    return pd.DataFrame(rows)
