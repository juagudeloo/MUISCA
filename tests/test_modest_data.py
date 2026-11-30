"""Tests for utils/modest_data.py: MODEST loading, quiet-Sun rescaling, cropping and SPINOR planes.

Synthetic tests use small arrays. The ``data`` tests read the MODEST scan in data/ and skip
when it is absent.
"""
from pathlib import Path

import numpy as np
import pytest

from utils.modest_data import ModestData, transform_modest_stokes_profiles

ROOT = Path(__file__).resolve().parent.parent
MODEST_DIR = ROOT / "data" / "hinode-MODEST" / "INV_560_AR11967"
needs_modest = pytest.mark.skipif(not (MODEST_DIR / "inverted_obs.1.fits").exists(),
                                  reason="MODEST scan absent")


# --- transform_modest_stokes_profiles ------------------------------------------------------

def test_transform_defaults_are_identity():
    """With default arguments the transform returns the input unchanged (I and V, float32)."""
    rng = np.random.default_rng(0)
    stokes = {"I": rng.random((2, 3, 7)), "V": rng.standard_normal((2, 3, 7))}
    out = transform_modest_stokes_profiles(stokes, np.arange(7.0))
    for k in ("I", "V"):
        np.testing.assert_allclose(out[k], stokes[k].astype(np.float32))


def test_transform_shift_moves_a_line_by_the_requested_samples():
    """A shift of +2 samples moves a line core two samples redward, i.e. about +2.04 km/s on Hinode.

    One Hinode sample is 21.5 mA, so a sign error in the shift would bias every velocity
    the model reads from MODEST. Scaling and reversing are checked on the same profile.
    """
    wl = np.arange(20.0)
    line = 1 - 0.5 * np.exp(-((wl - 8.0) ** 2) / 4.0)
    stokes = {"I": line[None, None], "V": np.zeros((1, 1, 20))}
    shifted = transform_modest_stokes_profiles(stokes, wl, shift_positions=2.0)["I"][0, 0]
    assert int(np.argmin(shifted)) == 10
    scaled = transform_modest_stokes_profiles(stokes, wl, i_scale=0.5)["I"][0, 0]
    np.testing.assert_allclose(scaled, 0.5 * line, rtol=1e-6)
    flipped = transform_modest_stokes_profiles(stokes, wl, invert_direction=True)["I"][0, 0]
    np.testing.assert_allclose(flipped, line[::-1], rtol=1e-6)


# --- Regions and masks ---------------------------------------------------------------------

def test_region_crop_keeps_cubes_and_maps_aligned():
    """A crop selects the same pixels in the Stokes cubes, the continuum and SPINOR's maps.

    Each pixel stores its own (y, x) code, so the crops must hold exactly the same codes.
    """
    y, x = np.mgrid[:6, :10]
    code = (100 * y + x).astype(float)
    m = ModestData()
    m.continuum = code
    m.obs_stokes = {"I": code[..., None]}
    m.prediction_stokes = {"I": 2 * code[..., None]}
    m.spinor_atm = {"T": {0.0: code}}
    r = m.extract_region(1, 4, 3, 8)
    coarse = r["obs_stokes"]["I"][..., 0]
    np.testing.assert_array_equal(r["continuum"], coarse)
    np.testing.assert_array_equal(r["prediction_stokes"]["I"][..., 0], 2 * coarse)
    np.testing.assert_array_equal(r["spinor_atm"]["T"][0.0], coarse)


def test_quiet_sun_factor_sets_the_quiet_sun_continuum_to_one():
    """The factor is 1 / mean I over the quiet-Sun region at the continuum wavelengths (dimensionless).

    The training profiles are normalized to the HSRA continuum, so the observed quiet Sun
    must have a mean continuum of exactly 1 after rescaling.
    """
    from utils.modest_data import CONTINUUM_INDICES, QUIET_SUN_REGION
    rng = np.random.default_rng(0)
    m = ModestData()
    m.obs_stokes = {"I": 0.9 + 0.05 * rng.random((120, 720, 8))}
    f = m.compute_qs_rescale_factor()
    y0, y1, x0, x1 = QUIET_SUN_REGION
    qs = m.obs_stokes["I"][y0:y1, x0:x1][..., list(CONTINUUM_INDICES)]
    assert f * qs.mean() == pytest.approx(1.0, rel=1e-6)


def test_mask_keeps_weakly_polarized_pixels():
    """The mask is True where mean |V| / I is at most the threshold, and masking sets the others to NaN."""
    m = ModestData(circular_polarization_threshold=0.01)
    m.obs_stokes = {"I": np.ones((1, 3, 4)), "V": np.array([[[0.0] * 4, [0.005] * 4, [0.05] * 4]])}
    m.apply_mask_to_data()
    assert m.mask.tolist() == [[True, True, False]]
    assert np.isnan(m.obs_stokes["V"][0, 2]).all() and not np.isnan(m.obs_stokes["V"][0, :2]).any()


def test_spinor_planes_map_to_the_right_quantities():
    """Each SPINOR quantity and node reads its own plane of inverted_atmos.fits (0-based).

    Every plane holds its own index, so a wrong default (e.g. reading the next parameter
    block) shows up as a wrong number. B_LOS is B cos(gamma), here gamma = 0.
    """
    m = ModestData()
    m.inverted_atmos = np.arange(23, dtype=np.float32)[:, None, None] * np.ones((1, 1, 1), np.float32)
    m.inverted_atmos[11:14] = 0.0                      # gamma = 0 degrees
    atm = m.build_spinor_atmosphere()
    assert [atm["T"][t][0, 0] for t in (-2.0, -0.8, 0.0)] == [5, 6, 7]
    assert [atm["Vlos"][t][0, 0] for t in (-2.0, -0.8, 0.0)] == [17, 18, 19]
    assert [atm["Blos"][t][0, 0] for t in (-2.0, -0.8, 0.0)] == [8, 9, 10]


# --- Real data: channel order and sign conventions ------------------------------------------

def _wfa(I: np.ndarray, V: np.ndarray, wl: np.ndarray) -> np.ndarray:
    """Least-squares weak-field B (G, positive toward the observer) from Fe I 6302.5 A."""
    dI = np.gradient(I, wl, axis=-1)
    c = 4.67e-13 * 6302.4936 ** 2 * 2.5
    return -(V * dI).sum(-1) / (c * (dI ** 2).sum(-1))


@needs_modest
@pytest.mark.data
def test_observed_stokes_channel_order_matches_spinor_fit():
    """Channel 1 of inverted_obs is V: it correlates with SPINOR's fitted V far better than Q or U do."""
    from astropy.io import fits
    with fits.open(MODEST_DIR / "inverted_obs.1.fits") as h:
        obs = np.asarray(h[0].data[150:250, 300:400], dtype=np.float64)
    with fits.open(MODEST_DIR / "inverted_profs.1.fits") as h:
        fit_v = np.asarray(h[0].data[150:250, 300:400, 1], dtype=np.float64)
    obs_amp = np.abs(obs).max(-1)               # (ny, nx, 4) peak amplitude per channel
    fit_amp = np.abs(fit_v).max(-1)
    corr = [np.corrcoef(obs_amp[..., k].ravel(), fit_amp.ravel())[0, 1] for k in range(4)]
    assert int(np.argmax(corr[1:])) + 1 == 1 and corr[1] > 0.9


@needs_modest
@pytest.mark.data
def test_loaded_v_gives_spinor_polarity():
    """The V that ModestData hands to the model gives B_LOS with SPINOR's polarity under the WFA.

    MURaM-trained models map NICOLE's V to B with the WFA sign (corr +0.94 on step 110),
    so the loaded Hinode V must give a positive WFA correlation with SPINOR's
    B cos(gamma) at log tau = -0.8. Raw Hinode V gives +0.86.
    """
    from utils.hinode_wavelengths import hinode_wavelength_grid
    m = ModestData()
    stokes = m.load_obs_stokes()
    m.load_inverted_atmos()
    atm = m.build_spinor_atmosphere()
    wl = hinode_wavelength_grid()
    win = (wl > 6302.2) & (wl < 6302.8)
    b = _wfa(stokes["I"][..., win].astype(np.float64), stokes["V"][..., win].astype(np.float64), wl[win])
    assert np.corrcoef(b.ravel(), atm["Blos"][-0.8].ravel())[0, 1] > 0.5


# --- MODEST cache round trip ---------------------------------------------------------------

def test_modest_cache_keeps_spinor_node_keys(tmp_path):
    """A cached SPINOR atmosphere reloads with exactly the same log tau keys (-2.0, -0.8, 0.0)."""
    import contextlib
    import io
    from utils.cache_manage import ModestDataCache
    cache = ModestDataCache(str(tmp_path))
    atm = {"T": {t: np.full((1, 1), 5000.0) for t in (-2.0, -0.8, 0.0)}}
    with contextlib.redirect_stdout(io.StringIO()):
        cache.save("h", {"spinor_atm": atm})
        back = cache.load("h")
    assert sorted(back["spinor_atm"]["T"]) == [-2.0, -0.8, 0.0]


# --- Q and U from MODEST -------------------------------------------------------------------

def test_transform_keeps_all_four_stokes_parameters():
    """The spectral transform shifts and returns Q and U like I and V (here a one-sample shift)."""
    wl = np.arange(6.0)
    base = np.arange(6.0).reshape(1, 1, 6)
    stokes = {k: base * (i + 1) for i, k in enumerate(("I", "Q", "U", "V"))}
    out = transform_modest_stokes_profiles(stokes, wl, shift_positions=1.0)
    assert set(out) == {"I", "Q", "U", "V"}
    np.testing.assert_allclose(out["U"][0, 0], 3 * (np.arange(6.0) - 1.0))


@needs_modest
@pytest.mark.data
def test_loaded_q_and_u_follow_nicoles_convention():
    """Observed Q and U load with NICOLE's sign convention: Q core ~ -cos(2 chi), U core ~ -sin(2 chi).

    chi is SPINOR's azimuth at log tau = -0.8. NICOLE gives Q < 0 for a field along x and
    U < 0 at 45 degrees (``tests/test_synthesis.py``), and raw Hinode Q and U follow the
    same form, so they must be loaded unflipped. Only pixels with a transverse field above
    300 G are used, where Q and U are well above the noise.
    """
    from utils.hinode_wavelengths import hinode_wavelength_grid
    m = ModestData()
    stokes = m.load_obs_stokes()
    atmos = m.load_inverted_atmos()
    wl = hinode_wavelength_grid()
    core = int(np.argmin(np.abs(wl - 6302.4936)))
    b_perp = atmos[9] * np.sin(np.deg2rad(atmos[12]))
    chi = np.deg2rad(atmos[15])
    sel = b_perp > 300.0
    q, u = stokes["Q"][..., core][sel], stokes["U"][..., core][sel]
    assert np.corrcoef(q, -np.cos(2 * chi[sel]))[0, 1] > 0.3
    assert np.corrcoef(u, -np.sin(2 * chi[sel]))[0, 1] > 0.3


@needs_modest
@pytest.mark.data
def test_model_input_is_the_raw_cube_rescaled_to_the_quiet_sun():
    """The model input is the observed I, Q, U, V times ``qs_rescale_factor``, on the observed grid.

    The factor sets the mean quiet-Sun continuum to 1 (the HSRA reference); the MODEST
    quiet-Sun continuum is about 0.97, so the factor lies between 1.0 and 1.06.
    """
    m = ModestData()
    data = m.load_all(apply_mask=False, use_cache=False)
    raw = m.load_obs_stokes()
    f = data["qs_rescale_factor"]
    assert 1.0 < f < 1.06
    for k in ("I", "Q", "U", "V"):
        assert data["prediction_stokes"][k].shape == raw[k].shape
        np.testing.assert_allclose(data["prediction_stokes"][k], f * raw[k], rtol=1e-6)
