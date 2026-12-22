"""The ways a model like this usually cheats, checked one by one."""
import pathlib, sys
import numpy as np
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import data, model


@pytest.fixture(scope='session')
def runners():
    return data.load()


def test_it_only_uses_what_is_known_at_20_km():
    assert set(data.KNOWN_AT_20K) == {'leg2', 'leg3', 'leg4', 'speed20', 'age', 'male'}


def test_changing_the_second_half_changes_no_input(runners, monkeypatch):
    """Scramble every clock time after 20 km. The inputs must not move at all."""
    real = data.pd.read_csv

    def slower_finish(*a, **k):
        d = real(*a, **k)
        for i, mark in enumerate(['25K', '30K', '35K', '40K', 'Official Time']):
            d[mark] = (data.pd.to_timedelta(d[mark], errors='coerce') + data.pd.to_timedelta(600 * (i + 1), unit='s')).astype(str)
        return d
    monkeypatch.setattr(data.pd, 'read_csv', slower_finish)
    changed = data.load()
    keys = ['year', 'person', *data.KNOWN_AT_20K]
    both = runners[keys].merge(changed[keys], on=keys)
    assert len(both) >= .99 * len(runners) and changed.crash.mean() > runners.crash.mean()


def test_nobody_had_already_crashed(runners):
    assert (runners[['leg2', 'leg3', 'leg4']].min().min()) >= .8 - 1e-9        # 20% down is a crash; exactly on the line can round either way


def test_shuffled_answers_cannot_be_predicted(runners):
    train, test = runners[runners.year != 2017].copy(), runners[runners.year == 2017]
    train['crash'] = np.random.default_rng(1).permutation(train.crash)
    assert model.score(test.crash.to_numpy(), model.boosted_trees(train, test))['auc'] == pytest.approx(.5, abs=.06)


def test_it_beats_the_simple_rule_only_a_little(runners):
    train, test = runners[runners.year != 2017], runners[runners.year == 2017]
    rule, trees = (model.score(test.crash.to_numpy(), f(train, test))['auc'] for f in (model.one_number, model.boosted_trees))
    assert .65 < rule < trees < .85
