import numpy as np
import pandas as pd
import pytest

from house_price.train import FEATURES


@pytest.fixture
def synthetic_data() -> tuple[pd.DataFrame, pd.Series]:
    """Small fake dataset with the real feature names and plausible value ranges."""
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame(
        {
            "MedInc": rng.uniform(0.5, 15, n),
            "HouseAge": rng.uniform(1, 52, n),
            "AveRooms": rng.uniform(2, 8, n),
            "AveBedrms": rng.uniform(0.8, 1.5, n),
            "Population": rng.uniform(10, 5000, n),
            "AveOccup": rng.uniform(1, 5, n),
            "Latitude": rng.uniform(32.5, 42, n),
            "Longitude": rng.uniform(-124.3, -114.3, n),
        }
    )[FEATURES]
    y = pd.Series(np.clip(0.4 * X["MedInc"] + rng.normal(0, 0.2, n), 0.15, 5.0), name="MedHouseVal")
    return X, y
