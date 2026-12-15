import numpy as np

from recsys.ingest import clean_title


def test_clean_title():
    assert clean_title("Matrix, The (1999)") == ("The Matrix", 1999.0)
    assert clean_title("Heat (1995)") == ("Heat", 1995.0)
    t, y = clean_title("Untitled")
    assert t == "Untitled" and np.isnan(y)
