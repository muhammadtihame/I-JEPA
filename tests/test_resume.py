"""Epoch-boundary training resume test."""

from __future__ import annotations

from jepa_lite.config import JEPAConfig
from jepa_lite.training.trainer import JEPATrainer


def test_resume_training_advances_epochs_and_steps(smoke_config: JEPAConfig) -> None:
    smoke_config.training.epochs = 1
    smoke_config.training.max_steps = None
    smoke_config.data.synthetic_train_size = 8
    smoke_config.training.batch_size = 4
    smoke_config.training.save_plots = False
    smoke_config.training.save_mask_visualizations = False

    t1 = JEPATrainer(smoke_config)
    r1 = t1.fit()
    assert r1.completed_epochs == 1
    assert r1.global_step == 2

    smoke_config.training.epochs = 2
    t2 = JEPATrainer(smoke_config)
    t2.resume_from(r1.latest_checkpoint)
    r2 = t2.fit()
    assert r2.completed_epochs == 2
    assert r2.global_step == 4
