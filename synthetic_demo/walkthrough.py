"""Walk through one review decision with fictional data.

From the project root run `python synthetic_demo/walkthrough.py`.
Only the demonstration dependencies are needed. The example creates no result files.
"""

from datetime import date

from threadpoolctl import threadpool_limits

from allocation import replay
from prediction import make_pairs, score
from synthetic import generate

# This example is deliberately small. It was picked after the demonstration
# was run to illustrate how the two rankings can produce different choices.
EXAMPLE_DAY = date(2013, 3, 26)
EXAMPLE_BASIN = "group-d-2"


def example_year():
    """Generate fictional monitoring visits and score one year in the first network."""
    visits = generate()
    # Each pair links the available history to the next sample. Only the history
    # contributes to the input features used to predict that next sample.
    pairs, features = make_pairs(visits)
    with threadpool_limits(limits=1):
        scores, _ = score(pairs, features)

    year = scores.loc[
        (scores["network"] == "development") & (scores["year"] == EXAMPLE_DAY.year)
    ]
    return year.to_dict("records")


def choose_records(rows):
    """Keep the review count fixed and compare two ways of filling those places."""
    # Replay the whole year first. A decision today uses up a place that could
    # have been used later. Looking at three stations alone would miss that.
    days, selected, matched, _ = replay(rows)
    eligible = {
        index
        for index, row in enumerate(rows)
        if days[index] == EXAMPLE_DAY
        and row["basin"] == EXAMPLE_BASIN
        and row["prior_high"] == 0
    }
    # In matched[schedule, ranking], the schedule supplies the number of
    # places. The ranking determines which records fill them.
    places = len(eligible & selected["history"])
    by_history = eligible & matched["history", "history"]
    by_forecast = eligible & matched["history", "concentration"]
    if (
        len(eligible) != 3
        or places != 1
        or len(by_history) != places
        or len(by_forecast) != places
    ):
        raise RuntimeError("This run does not match the three-station teaching example.")
    # In the independent run the forecast gives this group no places.
    # The matched comparison asks how it would use the one place instead.
    if eligible & selected["concentration"]:
        raise RuntimeError("The independent forecast schedule changed in this run.")
    return sorted(eligible), by_history, by_forecast


def main():
    """Display the available information first, followed by the observed outcomes."""
    rows = example_year()
    eligible, by_history, by_forecast = choose_records(rows)

    print("1. Choose one of three station records for review (fictional data).")
    print(
        "Recent history assigned one place to this group. Keep that place fixed for both rankings."
    )
    print("Both indicators were within the limits at each station's previous visit.")
    print(f"{'Station':<15} {'Recent history':>15} {'Forecast risk':>15}")
    for index in eligible:
        row = rows[index]
        print(f"{row['station']:<15} {row['history']:>15.1%} {row['concentration']:>15.1%}")

    print("\n2. Read each column separately. The highest score wins that column.")
    shortlists = [("Recent history", by_history), ("Forecast", by_forecast)]
    for label, chosen in shortlists:
        (selected_index,) = chosen
        print(f"{label} selects {rows[selected_index]['station']}.")

    print("\n3. Reveal the next samples. Both concentrations are in mg/L.")
    print("A transition means nitrogen above 0.9 or suspended solids above 150.")
    print(f"{'Station':<15} {'Nitrogen':>10} {'Solids':>10} {'Transition':>12}")
    for index in eligible:
        row = rows[index]
        answer = "yes" if row["transition"] else "no"
        print(f"{row['station']:<15} {row['nh']:>10.4f} {row['ss']:>10.4f} {answer:>12}")

    print("\n4. How many transitions did each shortlist include?")
    for label, chosen in shortlists:
        count = sum(rows[index]["transition"] for index in chosen)
        print(f"{label} included the transition: {'yes' if count else 'no'}.")
    print("If the forecast also set the number of places, it would assign none here.")
    print("This single example cannot tell us which method works better overall.")


if __name__ == "__main__":
    main()
