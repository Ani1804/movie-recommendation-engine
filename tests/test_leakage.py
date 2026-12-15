"""Run on the processed dev split if present; skipped otherwise."""
import pytest

from recsys.config import data_dir, load_config

pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")


@pytest.fixture(scope="module")
def inter():
    p = data_dir(load_config(), "processed") / "interactions.parquet"
    if not p.exists():
        pytest.skip("run `make split` first")
    return pd.read_parquet(p)


def test_no_heldout_item_in_train(inter):
    pos = inter[inter["is_pos"]]
    tr = pos[pos["split"] == 0][["u", "i"]]
    for k in (1, 2):
        held = pos[pos["split"] == k][["u", "i"]]
        assert len(tr.merge(held, on=["u", "i"])) == 0


def test_times_ordered_per_user(inter):
    pos = inter[inter["is_pos"]]
    g = pos.groupby(["u", "split"])["ts"].agg(["min", "max"]).unstack()
    ok = g[("max", 0)].isna() | (g[("max", 0)] < g[("min", 1)])
    assert ok.all()
    assert (g[("max", 1)] <= g[("min", 2)]).all()


def test_train_window_has_no_late_interactions(inter):
    w0 = inter[inter["window"] == 0]
    assert (w0["ts"] < w0["t_valid"]).all()


def test_index_maps_round_trip():
    d = data_dir(load_config(), "processed")
    if not (d / "user_ids.npy").exists():
        pytest.skip("run `make split` first")
    for name in ("user_ids", "item_ids"):
        ids = np.load(d / f"{name}.npy")
        assert (np.diff(ids) > 0).all()  # sorted unique => position is the index, lookup inverts it
        assert (np.searchsorted(ids, ids) == np.arange(len(ids))).all()
