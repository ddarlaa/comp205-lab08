# Your own tests (at least 2, besides the example). They must test real code.
import pandas as pd

from activity.data import prepare
from activity.windows import make_windows
from tests.test_pipeline import rec


def test_example_one_short_recording_gives_no_window():
    assert len(make_windows(rec("R1", "S01", "walking", 99))) == 0


def test_prepare_retains_magnitude_exactly_at_cutoff():
    raw = rec("R1", "S01", "walking", 2, ax=30.0)
    raw["ay"] = 40.0
    raw.loc[1, "az"] = 1.0

    clean = prepare(raw)

    assert clean["t_ms"].tolist() == [0]
    assert clean["acc_mag"].tolist() == [50.0]


def test_window_start_resets_for_each_recording():
    first = rec("R1", "S01", "walking", 5)
    second = rec("R2", "S01", "sitting", 6)
    first["t_ms"] += 200
    second["t_ms"] += 500
    readings = pd.concat([first, second], ignore_index=True)

    windows = make_windows(readings, size=2, step=2)

    starts = windows.groupby("recording_id")["start"].apply(list).to_dict()
    assert starts == {"R1": [0, 2], "R2": [0, 2, 4]}
