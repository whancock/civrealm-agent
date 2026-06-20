"""
Infrastructure check for the experience model seam (no learning algorithm).

Demonstrates the gist/episodic split:
  - the model is updated on EVERY closed history (unbiased gist),
  - the record is retained SELECTIVELY by the StoragePolicy,
  - a model is injected purely via a factory — nothing else changes.

The "model" here is a constant-returning test double, not a learner.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.experience import ExperienceBuffer, open_episode, close_episode
from agent.process_model import (
    ProcessModel, Prediction, StoragePolicy, ParametricModel, outcome_dimensions,
)
from agent.running_stats import RunningStats


def _open_and_close(buf, actor, process, *, turn_open, turn_close):
    exp = open_episode(
        kind="tile_improvement", goal=("maximize", "CitySize"), actor_id=actor,
        turn=turn_open, chain=("IrrigationLevel", "TileFood"), location=(1, 1),
        snapshot={"TileFood": 1.0}, t=0.0, process_name=process,
    )
    buf.add(exp)
    buf.close(actor, turn_close, {"TileFood": 2.0}, t=1.0)
    return exp


def test_nullmodel_retains_everything():
    """Cold start: with the NullModel (max uncertainty) every history is kept."""
    buf = ExperienceBuffer()                      # default = NullModel
    for i in range(3):
        _open_and_close(buf, actor=i, process="TileIrrigation",
                        turn_open=1, turn_close=3)
    assert len(buf.all_closed()) == 3, "NullModel should retain all (cold start)"
    # Prediction was stamped at open, even with no learner.
    assert buf.all_closed()[0].prediction is not None
    print(f"[PASS] NullModel retains all: closed={len(buf.all_closed())}")


class _ConfidentDouble(ProcessModel):
    """Test double: claims certainty and zero surprise, counts its updates.

    Not a learning algorithm — constants only — to exercise the seam: a model
    that is confident and unsurprised should cause storage to be SKIPPED, while
    still being updated on every close.
    """
    def __init__(self):
        self.updates = 0
    def predict(self, context):           return Prediction(model="double", uncertainty=0.0)
    def update(self, history):            self.updates += 1
    def surprise(self, prediction, h):    return 0.0
    def uncertainty(self, context):       return 0.0


def test_confident_model_gates_storage_but_still_learns():
    """A confident, unsurprised model: nothing retained, but the gist updates."""
    doubles = {}
    def factory():
        m = _ConfidentDouble()
        doubles["m"] = m            # capture the single per-process instance
        return m

    buf = ExperienceBuffer(model_factory=factory, policy=StoragePolicy())
    for i in range(4):
        _open_and_close(buf, actor=i, process="TileIrrigation",
                        turn_open=1, turn_close=3)

    assert len(buf.all_closed()) == 0, "confident+unsurprised → nothing retained episodically"
    assert doubles["m"].updates == 4, "gist must be updated on every close, retained or not"
    print(f"[PASS] gating works: retained={len(buf.all_closed())}, gist updates={doubles['m'].updates}")


# --- Welford primitive -------------------------------------------------------

def test_running_stats_mean_variance_merge():
    xs = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]   # mean 5, sum sq dev 32
    s = RunningStats()
    for x in xs:
        s.update(x)
    assert s.n == 8
    assert abs(s.mean - 5.0) < 1e-9
    assert abs(s.variance - 32 / 7) < 1e-9          # sample variance (n-1)
    assert abs(s.population_variance - 4.0) < 1e-9

    a, b = RunningStats(), RunningStats()
    for x in xs[:4]:
        a.update(x)
    for x in xs[4:]:
        b.update(x)
    a.merge(b)
    assert a.n == 8 and abs(a.mean - 5.0) < 1e-9 and abs(a.variance - 32 / 7) < 1e-9
    print("[PASS] RunningStats mean/variance/merge")


# --- Parametric model --------------------------------------------------------

def _hist(turns, food_open, food_close, fail=False):
    exp = open_episode(
        kind="tile_improvement", goal=("maximize", "CitySize"), actor_id=1,
        turn=0, chain=("TileFood",), location=(0, 0),
        snapshot={"TileFood": food_open}, t=0.0, process_name="TileIrrigation",
    )
    close_episode(exp, turns, {"TileFood": food_close}, t=float(turns), failure=fail)
    return exp


def test_outcome_dimensions():
    dims = outcome_dimensions(_hist(2, 1.0, 2.5))
    assert dims["turns_taken"] == 2.0
    assert dims["success"] == 1.0
    assert abs(dims["d_TileFood"] - 1.5) < 1e-9
    assert outcome_dimensions(_hist(2, 1.0, 1.0, fail=True))["success"] == 0.0
    print("[PASS] outcome_dimensions: duration / success / per-quantity delta")


def test_parametric_model_learns_predicts_surprises():
    m = ParametricModel(warmup=3)
    assert m.uncertainty(None) >= 1.0, "cold start must be uncertain (retain everything)"

    for t in [2, 3, 2, 3, 2, 3, 2, 3]:               # turns mean 2.5, sd ~0.53
        m.update(_hist(t, 1.0, 2.0))                 # +1 food every time

    pred = m.predict(None)
    assert 2.4 < pred.values["turns_taken"] < 2.6
    assert abs(pred.values["d_TileFood"] - 1.0) < 1e-9
    assert m.uncertainty(None) < 1.0, "warmed up → confident enough to gate"

    assert m.surprise(pred, _hist(2, 1.0, 2.0)) < 2.0, "typical duration is unsurprising"
    assert m.surprise(pred, _hist(6, 1.0, 2.0)) > 2.0, "6 turns is a duration outlier"
    assert m.surprise(pred, _hist(3, 1.0, 5.0)) > 2.0, "+4 food is an effect outlier"
    print("[PASS] ParametricModel learns mean/std, predicts, and flags z-outliers")


if __name__ == "__main__":
    test_nullmodel_retains_everything()
    test_confident_model_gates_storage_but_still_learns()
    test_running_stats_mean_variance_merge()
    test_outcome_dimensions()
    test_parametric_model_learns_predicts_surprises()
    print("\nAll process_model infra tests passed.")
