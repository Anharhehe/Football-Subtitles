import time

import numpy as np

from fbsubs.correct import Corrector
from fbsubs.match_setup import MatchSetup, Player


def test_corrector_performance():
    players = [
        Player(f"Player{index} Surname{index}", f"Team{index % 2}")
        for index in range(46)
    ]
    setup = MatchSetup(
        "speed", "Team0", "Team1", players, {}, [], "2026-01-01T00:00:00Z"
    )
    corrector = Corrector(setup, {}, {})
    sentences = [
        "the midfielder passes quickly across the field while defenders watch and "
        "the crowd cheers loudly but the referee allows play to continue near "
        "the penalty area during a tense final moment"
        for _ in range(200)
    ]
    timings = []
    for sentence in sentences:
        start = time.perf_counter()
        corrector.correct(sentence, "es")
        timings.append((time.perf_counter() - start) * 1000)
    assert np.mean(timings) < 15
    assert np.percentile(timings, 95) < 40
