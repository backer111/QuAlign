"""Paths shared by training, validation and test evaluation."""

from pathlib import Path


def validation_dir(dataset, scenario, *, backbone=False):
    phase = "backbone_validation" if backbone else "validation"
    return Path("outputs") / dataset / scenario / phase


def residual_input_dir(dataset):
    return Path("outputs") / dataset / "inductive" / "residual_inputs"
