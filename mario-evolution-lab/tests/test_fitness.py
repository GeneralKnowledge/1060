from mel.evaluation.fitness import LegacyFitness, ProgressFitness


def info(x=0, lives=4, score=0, dead=False, complete=False):
    return {"x": x, "lives": lives, "score": score, "coins": 0, "dead": dead, "level_complete": complete}


def test_legacy_stall_counts_score_not_movement():
    f = LegacyFitness()
    f.start(info())
    stop = False
    n = 0
    while not stop:
        n += 1
        stop = f.update(0.0, info(x=n))  # moving right, never scoring
    # the original's counter starts at 0 and best fitness is 0, so it stops at 350
    assert n == 350 and f.result().stop_reason == "stall"
    assert f.result().components["progress"] == 350  # tracked, but...
    assert f.result().fitness == 0.0  # ...never rewarded (the original xMax quirk)


def test_legacy_adds_score_at_end_and_stops_at_first_death():
    f = LegacyFitness()
    f.start(info())
    assert not f.update(100.0, info(x=5, score=10))
    assert f.update(0.0, info(x=6, lives=3, score=10))
    r = f.result()
    assert r.fitness == 110.0 and r.stop_reason == "life_lost"


def test_progress_fitness_rewards_distance_and_completion():
    f = ProgressFitness(stall_frames=10, completion_bonus=1000, time_bonus_per_frame=1.0, max_frames=100)
    f.start(info(x=16))
    for x in range(17, 40):
        assert not f.update(0.0, info(x=x))
    assert f.update(0.0, info(x=40, complete=True))
    r = f.result()
    assert r.components["progress"] == 24 and r.components["completed"]
    assert r.fitness == 24 + 1000 + (100 - 24)


def test_progress_fitness_ignores_score_and_stalls_on_position():
    f = ProgressFitness(stall_frames=5)
    f.start(info(x=10))
    stops = [f.update(500.0, info(x=10, score=1000)) for _ in range(5)]
    assert stops[-1] and not any(stops[:-1])
    assert f.result().fitness == 0
