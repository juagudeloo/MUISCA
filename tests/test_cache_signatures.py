"""Cache-signature regressions: every setting that changes cached content must change the signature.

Training caches data in two layers (see utils/cache_manage.py). The per-step cache holds the
degraded Stokes profiles, the MHD targets and the physics approximations, all un-normalized.
The balanced cache holds normalized tensors and the approximations again. If a setting
changes what a layer stores but not that layer's signature, the cache silently serves stale
data.

Each test changes one setting and checks that the relevant signature changes. The balanced
signature contains the whole per-step signature and the SHA-256 of both normalization files.
"""
import dataclasses

import pytest

from scripts.base_training import (
    TrainingConfig,
    build_balanced_cache_signature,
    build_cache_config_signature,
)
from utils.cache_manage import BalancedTrainDataCache, MuramDataCache

STEPS = [110, 120, 130, 140]


def _variant(**changes) -> TrainingConfig:
    """Default TrainingConfig with some fields replaced."""
    return dataclasses.replace(TrainingConfig(), **changes)


def _raw_hash(config: TrainingConfig) -> str:
    """Per-step cache hash, as the training script computes it."""
    return MuramDataCache.make_config_hash(build_cache_config_signature(config))


def _balanced_hash(config: TrainingConfig) -> str:
    """Balanced cache hash, as the training script computes it."""
    return BalancedTrainDataCache.make_signature_hash(build_balanced_cache_signature(config, STEPS))


# Settings that change the per-step cache: the degraded profiles or the approximations.
RAW_CASES = [
    pytest.param({"wl_range": (10, 60)}, id="wl_range (WFA and Doppler window)"),
    pytest.param({"central_wavelength": 6302.5}, id="central_wavelength (WFA and Doppler)"),
    pytest.param({"temp_continuum_indices": [0, 1, 2, 3]}, id="temp_continuum_indices (black body)"),
    pytest.param({"temp_continuum_wavelength": 6300.9}, id="temp_continuum_wavelength (black body)"),
    pytest.param({"stokes_cont_indices": [4, 5, 6, 7]}, id="stokes_cont_indices"),
    pytest.param({"lande_factor": 2.5}, id="lande_factor (WFA)"),
    pytest.param({"lsf_path": "hinode-MODEST/PSFs/other.psf"}, id="lsf_path (spectral degradation)"),
    pytest.param({"spatial_psf": False}, id="spatial_psf (spatial degradation)"),
    pytest.param({"psf_path": "hinode-MODEST/PSFs/hinode_psf_bin.0.08.fits"}, id="psf_path"),
    pytest.param({"pixel_km": 50.0}, id="pixel_km (PSF resampling)"),
]

# Settings that change the balanced cache: the same approximations it copies, plus the
# normalization (it stores normalized tensors).
BALANCED_CASES = [
    pytest.param({"temp_continuum_indices": [0, 1, 2, 3]}, id="temp_continuum_indices (black body)"),
    pytest.param({"stokes_cont_indices": [4, 5, 6, 7]}, id="stokes_cont_indices"),
    pytest.param({"wl_range": (10, 60)}, id="wl_range (WFA and Doppler window)"),
    pytest.param({"central_wavelength": 6302.5}, id="central_wavelength (WFA and Doppler)"),
    pytest.param({"lande_factor": 2.5}, id="lande_factor (WFA)"),
    pytest.param({"spatial_psf": False}, id="spatial_psf (spatial degradation)"),
    pytest.param({"lsf_path": "hinode-MODEST/PSFs/other.psf"}, id="lsf_path (spectral degradation)"),
]


BOTH_CASES = [
    pytest.param({"spatial_psf": False}, id="spatial_psf"),
]


@pytest.mark.parametrize("changes", BOTH_CASES)
def test_profile_settings_change_both_signatures(changes):
    """The PSF setting changes both cache signatures (it changes the cached profiles)."""
    assert _raw_hash(_variant(**changes)) != _raw_hash(TrainingConfig())
    assert _balanced_hash(_variant(**changes)) != _balanced_hash(TrainingConfig())


@pytest.mark.parametrize("channels", [("I", "V"), ("I", "V", "Q", "U")], ids=["I V", "reordered"])
def test_input_channels_change_only_the_balanced_signature(channels):
    """The channel set and order change the balanced signature but not the per-step one.

    The balanced cache stores the stacked, normalized model input, so a 2-channel or
    reordered input must not reuse it. The per-step cache stores all four Stokes parameters
    whatever the model uses, so runs with different channels share it.
    """
    assert _raw_hash(_variant(stokes_channels=channels)) == _raw_hash(TrainingConfig())
    assert _balanced_hash(_variant(stokes_channels=channels)) != _balanced_hash(TrainingConfig())


@pytest.mark.parametrize("changes", RAW_CASES)
def test_setting_changes_the_per_step_cache_signature(changes):
    """Changing a setting that alters the per-step cache's content gives a new hash.

    Covers the window and wavelength of the WFA and Doppler approximations, the Lande
    factor, the black-body continuum points, the Stokes continuum points and the LSF file.
    """
    assert _raw_hash(_variant(**changes)) != _raw_hash(TrainingConfig())


@pytest.mark.parametrize("changes", BALANCED_CASES)
def test_setting_changes_the_balanced_cache_signature(changes):
    """Changing a setting that alters the balanced cache's content gives a new hash.

    The balanced cache copies the approximations and stores tensors normalized with the
    current statistics, so the approximation settings and the normalization statistics
    must all be part of its signature. Otherwise, recomputed statistics would train on
    tensors normalized with the previous ones.
    """
    assert _balanced_hash(_variant(**changes)) != _balanced_hash(TrainingConfig())


def test_signatures_ignore_settings_that_do_not_change_the_data():
    """Optimizer and noise settings must not invalidate either cache (a full rebuild takes hours).

    The noise is drawn anew for every training batch and never cached, so changing its sigma
    must not rebuild anything.
    """
    other = _variant(learning_rate=TrainingConfig().learning_rate * 10, n_epochs=TrainingConfig().n_epochs + 1,
                     hinode_noise=0.0)
    assert _raw_hash(other) == _raw_hash(TrainingConfig())
    assert _balanced_hash(other) == _balanced_hash(TrainingConfig())


def test_balanced_signature_changes_with_the_training_steps():
    """A different set of training steps gives a new balanced hash (it is cached per step set)."""
    base = build_balanced_cache_signature(TrainingConfig(), STEPS)
    other = build_balanced_cache_signature(TrainingConfig(), STEPS[:-1])
    assert BalancedTrainDataCache.make_signature_hash(base) != BalancedTrainDataCache.make_signature_hash(other)


def test_regenerated_source_files_change_both_signatures(tmp_path):
    """Rewriting a step's source files (same names, new content) changes both cache hashes.

    Regenerated steps keep their file names, so without the source fingerprint the caches
    would serve stale profiles and targets after a regeneration.
    """
    sim = tmp_path / "muram-simulation"
    sim.mkdir()
    for name in ("stokes_110_nicole_tau500.npy", "atmos_110_tau500.npz"):
        (sim / name).write_bytes(b"old")
    cfg = _variant(data_path=str(tmp_path))
    raw0 = MuramDataCache.make_config_hash(build_cache_config_signature(cfg, step=110))
    bal0 = BalancedTrainDataCache.make_signature_hash(build_balanced_cache_signature(cfg, [110]))
    (sim / "atmos_110_tau500.npz").write_bytes(b"regenerated, longer")
    assert MuramDataCache.make_config_hash(build_cache_config_signature(cfg, step=110)) != raw0
    assert BalancedTrainDataCache.make_signature_hash(build_balanced_cache_signature(cfg, [110])) != bal0


def test_recomputed_normalization_statistics_change_the_balanced_signature(tmp_path):
    """Rewriting a normalization JSON in place (same path, new content) changes the balanced hash.

    The balanced cache stores normalized tensors. Recomputed statistics keep the file names,
    so the path alone would let the cache serve tensors normalized with stale statistics.
    """
    stats = tmp_path / "normalization_stats" / "nicole_tau500"
    stats.mkdir(parents=True)
    (stats / "mhd_normalization.json").write_text("{}")
    (stats / "stokes_normalization.json").write_text("{}")
    cfg = _variant(data_path=str(tmp_path))
    before = BalancedTrainDataCache.make_signature_hash(build_balanced_cache_signature(cfg, [110]))
    (stats / "stokes_normalization.json").write_text('{"I": {"mean": 0.9}}')
    assert BalancedTrainDataCache.make_signature_hash(build_balanced_cache_signature(cfg, [110])) != before
