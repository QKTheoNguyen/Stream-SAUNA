import pytest
import yaml

from starvc import experiments as E
from starvc.training import meta as M


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("STARVC_DATA", str(tmp_path / "data"))
    root = tmp_path / "data" / "runs"
    export = root / "exp900-base" / "stage1_asr" / "export"
    export.mkdir(parents=True)
    (export / "model.safetensors").write_bytes(b"")
    return root


def write_exp(tmp_path, name, stages, **extra):
    f = tmp_path / f"{name}.yaml"
    f.write_text(yaml.safe_dump({"description": "test", "stages": stages, **extra}))
    return f


def test_plan_chains_and_overrides(tmp_path, root):
    f = write_exp(tmp_path, "exp901-drop", {
        "stage1_asr": {"reuse": "exp900-base"},
        "stage2_vc": {"model.speaker_adapter.dropout": 0.3, "optim.lr": 3e-5},
        "stage3_joint": {},
    }, keep_checkpoints=True)
    name, plans = E.plan(f, root)
    assert name == "exp901-drop"
    assert [p.action for p in plans] == ["reuse", "train", "train"]
    s2, s3 = plans[1].config, plans[2].config
    assert s2.run_dir == root / "exp901-drop" / "stage2_vc"
    assert s2.init_from == str(root / "exp900-base" / "stage1_asr" / "export")
    assert s3.init_from == str(root / "exp901-drop" / "stage2_vc" / "export")
    assert s2.model_config().speaker_adapter["dropout"] == 0.3
    assert s3.model_config().speaker_adapter["dropout"] == 0.1  # base untouched
    assert s2.optim.lr == 3e-5 and s2.experiment == "exp901-drop" and s2.trainer.keep_checkpoints


def test_plan_resume_done_conflict(tmp_path, root):
    stages = {"stage1_asr": {"reuse": "exp900-base"}, "stage2_vc": {}, "stage3_joint": {}}
    f = write_exp(tmp_path, "exp902-x", stages)
    _, plans = E.plan(f, root)
    for p in plans[1:]:
        p.run_dir.mkdir(parents=True)
        (p.run_dir / M.CONFIG).write_text(yaml.safe_dump(p.config.resolved_dict()))

    _, plans = E.plan(f, root)
    assert [p.action for p in plans[1:]] == ["resume", "conflict"]  # stage 3 waits on a retrained stage 2

    M.update_meta(plans[1].run_dir, status="done")
    M.update_meta(plans[2].run_dir, status="failed")
    _, plans = E.plan(f, root)
    assert [p.action for p in plans[1:]] == ["done", "resume"]

    # max_steps and device count do not count as changes; lr does.
    f = write_exp(tmp_path, "exp902-x", {**stages, "stage2_vc": {"optim.max_steps": 99, "trainer.devices": 4}})
    assert [p.action for p in E.plan(f, root)[1][1:]] == ["done", "resume"]
    f = write_exp(tmp_path, "exp902-x", {**stages, "stage2_vc": {"optim.lr": 1.0}})
    _, plans = E.plan(f, root)
    assert [p.action for p in plans[1:]] == ["conflict", "conflict"]
    assert plans[1].diff == ["optim.lr"]


def test_plan_rejects_bad_specs(tmp_path, root):
    with pytest.raises(ValueError, match="expNNN"):
        E.plan(write_exp(tmp_path, "my-exp", {"stage1_asr": {}}), root)
    (root / "exp903-other").mkdir()
    with pytest.raises(ValueError, match="already used"):
        E.plan(write_exp(tmp_path, "exp903-mine", {"stage1_asr": {}}), root)
    with pytest.raises(FileNotFoundError, match="no export"):
        E.plan(write_exp(tmp_path, "exp904-a", {"stage1_asr": {"reuse": "exp999-missing"}}), root)
    with pytest.raises(ValueError, match="does not exist"):  # stage 2 alone has nothing to init from
        E.plan(write_exp(tmp_path, "exp905-a", {"stage2_vc": {}}), root)


def test_resolve_export(root):
    exp = root / "exp906-r"
    for stage in ("stage2_vc", "stage3_joint"):
        (exp / stage / "export").mkdir(parents=True)
    (exp / "stage3_joint_old-20260101-000000" / "export").mkdir(parents=True)
    assert E.resolve_export("exp906-r", root) == ("exp906-r/stage3_joint", exp / "stage3_joint" / "export")
    assert E.resolve_export("exp906-r/stage2_vc", root)[1] == exp / "stage2_vc" / "export"
    with pytest.raises(FileNotFoundError):
        E.resolve_export("exp906-r/stage1_asr", root)
