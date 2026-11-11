"""Resume must restore every learned tensor and retain the previous best model."""
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rl4co")
from baseline.mvr_cache.training import StreamingREINFORCE
from scripts.train_mvr_cache_splitter import PreservedBestCheckpoint
from lightning.pytorch.callbacks import ModelCheckpoint


def tiny_model():
    model = StreamingREINFORCE.__new__(StreamingREINFORCE)
    torch.nn.Module.__init__(model)
    model.policy = torch.nn.Module()
    model.policy.lm = torch.nn.Linear(2, 2).requires_grad_(False)
    model.policy.head = torch.nn.Linear(2, 1)
    model.calibrator = torch.nn.Linear(1, 1)
    model.resume_run = Path("unused")
    model.resume_audit = {}
    return model


def test_resume_requires_all_learned_weights_and_keeps_local_frozen_encoder():
    model = tiny_model()
    frozen = {k:v.clone() for k,v in model.state_dict().items() if ".lm." in k}
    saved = {k:torch.full_like(v, 0.125) for k,v in model.state_dict().items() if ".lm." not in k}
    model.load_state_dict(saved)
    assert all(torch.equal(model.state_dict()[k], v) for k,v in saved.items())
    assert all(torch.equal(model.state_dict()[k], v) for k,v in frozen.items())
    missing = dict(saved)
    del missing["calibrator.weight"]
    with pytest.raises(ValueError, match="Invalid resume keys"):
        model.load_state_dict(missing)
    invalid = dict(saved)
    invalid["policy.head.weight"] = torch.full_like(saved["policy.head.weight"], float("nan"))
    with pytest.raises(ValueError, match="Nonfinite"):
        model.load_state_dict(invalid)


def test_best_checkpoint_and_selection_score_survive_new_run_directory(tmp_path):
    old = ModelCheckpoint(dirpath=tmp_path / "old", monitor="val/reward", mode="max", save_last=True)
    source = tmp_path / "old/epoch=4.ckpt"
    source.parent.mkdir()
    source.write_bytes(b"previous-best")
    old.best_model_path = old.kth_best_model_path = str(source)
    old.best_model_score = old.kth_value = torch.tensor(-0.37853)
    old.best_k_models = {str(source):old.best_model_score}
    new = PreservedBestCheckpoint(dirpath=tmp_path / "new", monitor="val/reward", mode="max")
    assert new.state_key == old.state_key
    new.load_state_dict(old.state_dict())
    assert new.best_model_score == old.best_model_score
    assert Path(new.best_model_path).is_relative_to(tmp_path / "new")
    assert Path(new.best_model_path).read_bytes() == source.read_bytes()
    assert new.best_k_models == {new.best_model_path:old.best_model_score}
    assert source.exists()
