"""Run the geographical test on the two additional rivers.

The main driver supplies a temporary study directory and a copy of the model code. Start in
analysis.main for the sequence of steps. The script creates private tables and checks before
drawing the sampling-date diagnostic from those results.
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here / "code"))
from analysis import main

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use a standard interpreter with assertions enabled.")
    main(Path(sys.argv[1]).expanduser().resolve() if len(sys.argv) > 1 else here.parents[1])
    from plot_dates import plot

    plot()
