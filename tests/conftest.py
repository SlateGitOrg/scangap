from __future__ import annotations

import pytest

from scangap.compare import compare_groups
from scangap.dataio import Dataset, load_dataset, load_truth
from scangap.episodes import build_episodes
from scangap.generator import GenConfig, generate


@pytest.fixture(scope="session")
def fleet_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("fleet")
    generate(GenConfig(seed=11)).write(out)
    return out


@pytest.fixture(scope="session")
def dataset(fleet_dir) -> Dataset:
    return load_dataset(fleet_dir)


@pytest.fixture(scope="session")
def truth(fleet_dir) -> dict:
    return load_truth(fleet_dir / "truth.json")


@pytest.fixture(scope="session")
def episode_set(dataset):
    return build_episodes(dataset, 90)


@pytest.fixture(scope="session")
def compare_result(dataset, episode_set):
    return compare_groups(
        episode_set.episodes,
        dataset.assets,
        by="business_unit",
        severity="high",
        tau=90,
        boot=200,
        seed=5,
    )
