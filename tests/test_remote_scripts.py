"""Unit tests for experiment runner command generation and tmux helpers."""
import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.run_experiments import (
    Experiment,
    make_stage1_cmd,
    make_stage2_cmd,
    suite_smoke_test,
    suite_cifar100lt_main,
    suite_cifar100lt_ablations,
)


class TestCommandGeneration:
    def test_stage1_cmd_format(self):
        cmd = make_stage1_cmd("cifar100lt_ce_if100", seed=1)
        assert "train_stage1.py" in cmd
        assert "experiment=cifar100lt_ce_if100" in cmd
        assert "seed=1" in cmd

    def test_stage2_cmd_format(self):
        cmd = make_stage2_cmd("cifar100lt_cbrm_bs_if100_stage2", 1, "outputs/s1/best.pt")
        assert "train_stage2.py" in cmd
        assert "experiment=cifar100lt_cbrm_bs_if100_stage2" in cmd
        assert "stage1_checkpoint=outputs/s1/best.pt" in cmd

    def test_stage1_cmd_extra_args(self):
        cmd = make_stage1_cmd("cifar100lt_bs_if100", 42, "train.epochs=10")
        assert "seed=42" in cmd
        assert "train.epochs=10" in cmd


class TestSuiteDefinitions:
    def test_smoke_test_suite(self):
        exps = suite_smoke_test()
        assert len(exps) == 2
        assert exps[0].name == "smoke_s1"
        assert exps[1].name == "smoke_s2"
        assert exps[1].depends_on == "smoke_s1"

    def test_cifar100lt_main_structure(self):
        exps = suite_cifar100lt_main([1], [100])
        names = [e.name for e in exps]
        # Should have CE, Focal, LDAM, BS, cRT s1, cRT s2, CBRM s1, CBRM s2
        assert "ce_if100_s1" in names
        assert "focal_if100_s1" in names
        assert "ldam_if100_s1" in names
        assert "bs_if100_s1" in names
        assert "crt_s1_if100_s1" in names
        assert "crt_s2_if100_s1" in names
        assert "cbrm_bs_s1_if100_s1" in names
        assert "cbrm_bs_s2_if100_s1" in names

    def test_cifar100lt_main_dependencies(self):
        exps = suite_cifar100lt_main([1], [100])
        exp_dict = {e.name: e for e in exps}
        # Stage 2 should depend on corresponding stage 1
        assert exp_dict["crt_s2_if100_s1"].depends_on == "crt_s1_if100_s1"
        assert exp_dict["cbrm_bs_s2_if100_s1"].depends_on == "cbrm_bs_s1_if100_s1"

    def test_ablations_have_dependencies(self):
        exps = suite_cifar100lt_ablations()
        # All ablations (except stage-1) should depend on abl_cbrm_s1
        for e in exps:
            if e.name != "abl_cbrm_s1":
                assert e.depends_on == "abl_cbrm_s1"


class TestExperimentDataclass:
    def test_defaults(self):
        e = Experiment(name="test", command="echo hello")
        assert e.gpu is None
        assert e.stage == 1
        assert e.depends_on is None
