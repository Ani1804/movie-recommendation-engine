from recsys.config import load_config


def test_config_loads():
    c = load_config()
    assert c.seed == 42 and c["split"]["test_last_n"] == 5
