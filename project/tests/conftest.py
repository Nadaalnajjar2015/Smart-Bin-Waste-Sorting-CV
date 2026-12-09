import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # project/
WORK = os.path.join(ROOT, "work")
SITE = os.path.join(ROOT, "demo_site")
sys.path.insert(0, SITE)


@pytest.fixture(scope="session")
def predictor():
    from inference import Predictor
    return Predictor()


@pytest.fixture(scope="session")
def client():
    import server
    server.init()
    server.app.config["TESTING"] = True
    return server.app.test_client()


@pytest.fixture(scope="session")
def split():
    import pandas as pd
    return pd.read_csv(os.path.join(WORK, "split.csv"))
