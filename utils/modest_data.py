"""Hinode/SP observations from the MODEST catalog (AR 11967 scan) and their SPINOR 2D inversion.

:class:`ModestData` loads the observed Stokes cube (0.32 arcsec pixels, 112 wavelengths,
continuum-normalized), the SPINOR inversion (atmosphere at log tau = -2.0, -0.8, 0.0 and
the fitted profiles) and the continuum map, and prepares the model input: the observed
cube on its own grid, times one factor that sets the quiet-Sun continuum to 1 (the HSRA
reference of the training profiles). Neither the PSF nor the noise is removed; the model is
trained on profiles degraded with both.

Arrays are ``(ny, nx, n_wl)`` for Stokes cubes and ``(ny, nx)`` for maps: rows are the
scan's y, columns its x. SPINOR velocities are positive for a redshift and B_LOS is
B cos(gamma), positive toward the observer.

Examples:
    Load the whole scene as the analysis does (needs the MODEST files)::

        modest = ModestData()
        data = modest.load_all(apply_mask=False)
        data["prediction_stokes"]["I"].shape   # (390, 858, 112)
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u
from astropy.io import fits
from matplotlib.colors import SymLogNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable

from utils.cache_manage import ModestDataCache
from utils.hinode_wavelengths import (
	N_WL_INVERTED,
	N_WL_OBSERVED,
	hinode_wavelength_grid,
	read_hinode_wavelength_metadata,
)

STOKES_KEYS = ("I", "Q", "U", "V")
# Quiet-Sun region of the scan, (y_start, y_end, x_start, x_end) on the observed grid.
QUIET_SUN_REGION = (0, 100, 600, 700)
# Continuum wavelength indices (the first four samples of the 112-point grid).
CONTINUUM_INDICES = (0, 1, 2, 3)


def transform_modest_stokes_profiles(
	stokes: Dict[str, np.ndarray],
	wavelength_angstrom: np.ndarray,
	shift_positions: float = 0.0,
	i_scale: float = 1.0,
	v_scale: float = 1.0,
	invert_direction: bool = False,
	edge_extrapolation_points: int = 4,
) -> Dict[str, np.ndarray]:
	"""Apply optional spectral transformations to MODEST Stokes cubes, in a fixed order.

	The order is: reverse the wavelength axis, shift by a (fractional) number of samples,
	then scale (``i_scale`` on I, Q and U, ``v_scale`` on V). The shift interpolates linearly; samples that move in from beyond
	the edges are extrapolated with a straight line fitted to the
	``edge_extrapolation_points`` outermost samples. With the defaults the output equals
	the input. Every Stokes parameter present (I, Q, U, V) is transformed and returned;
	other keys are dropped.

	Args:
	    stokes: Dict with ``"I"`` and any of ``"Q"``, ``"U"``, ``"V"``, cubes of shape
	        ``(ny, nx, n_wl)``.
	    wavelength_angstrom: Wavelength axis, 1-D, ``n_wl`` points (used for checks only).
	    shift_positions: Shift in samples; positive moves features to longer wavelength
	        (one Hinode sample is 21.5 mA, about 1.02 km/s).
	    i_scale: Factor applied to I, Q and U.
	    v_scale: Factor applied to V.
	    invert_direction: Reverse the wavelength axis first.
	    edge_extrapolation_points: Samples used for the edge line fits (at least 2).

	Returns:
	    Float32 cubes for the Stokes parameters present; the input is not modified.

	Raises:
	    KeyError: If I is missing.
	    ValueError: If the shapes disagree with each other or with the wavelength axis.

	Examples:
	    >>> wl = np.arange(5.0)
	    >>> stokes = {"I": np.arange(5.0).reshape(1, 1, 5), "V": np.zeros((1, 1, 5))}
	    >>> out = transform_modest_stokes_profiles(stokes, wl, shift_positions=1.0, i_scale=2.0)
	    >>> out["I"].ravel().tolist()      # shifted right by one sample, edge extrapolated
	    [-2.0, 0.0, 2.0, 4.0, 6.0]
	"""
	if "I" not in stokes:
		raise KeyError("stokes dictionary must contain 'I'")

	wl = np.asarray(wavelength_angstrom, dtype=np.float64)
	if wl.ndim != 1:
		raise ValueError(f"wavelength_angstrom must be 1D, got shape {wl.shape}")

	keys = [k for k in STOKES_KEYS if k in stokes]
	cubes = {k: np.asarray(stokes[k], dtype=np.float32) for k in keys}
	shape = cubes["I"].shape
	for k, cube in cubes.items():
		if cube.shape != shape:
			raise ValueError(f"Stokes shape mismatch: I{shape} vs {k}{cube.shape}")
	if len(shape) != 3:
		raise ValueError(f"Expected Stokes cubes with shape (ny, nx, nwl), got {shape}")
	if shape[2] != wl.size:
		raise ValueError(
			f"Wavelength size mismatch: nwl={shape[2]} in Stokes but {wl.size} wavelength points"
		)

	# Work on copies to keep the input dictionary unchanged.
	out = {k: np.array(c, copy=True) for k, c in cubes.items()}
	if invert_direction:
		out = {k: c[:, :, ::-1] for k, c in out.items()}

	def _fit_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
		"""Slope and intercept of a least-squares line (constant if only one point)."""
		if x.size < 2:
			return 0.0, float(y[0]) if y.size > 0 else 0.0
		a, b = np.polyfit(x, y, 1)
		return float(a), float(b)

	def _shift_cube(cube: np.ndarray, delta_positions: float) -> np.ndarray:
		"""Shift every spectrum by ``delta_positions`` samples with linear edge extrapolation."""
		if abs(delta_positions) < 1e-14:
			return cube

		shifted = np.array(cube, copy=True)
		nwl = shifted.shape[2]
		grid = np.arange(nwl, dtype=np.float64)
		query_grid = grid - float(delta_positions)
		grid_min = 0.0
		grid_max = float(nwl - 1)

		ny, nx, _ = shifted.shape
		for iy in range(ny):
			for ix in range(nx):
				spec = shifted[iy, ix, :]
				finite = np.isfinite(spec)
				if np.count_nonzero(finite) < 2:
					continue

				x = grid[finite]
				y = spec[finite].astype(np.float64)

				if x.size < 2:
					continue

				y_interp = np.interp(query_grid, x, y)

				k = max(2, min(int(edge_extrapolation_points), x.size))
				a_left, b_left = _fit_line(x[:k], y[:k])
				a_right, b_right = _fit_line(x[-k:], y[-k:])

				left_mask = query_grid < grid_min
				right_mask = query_grid > grid_max
				if np.any(left_mask):
					y_interp[left_mask] = a_left * query_grid[left_mask] + b_left
				if np.any(right_mask):
					y_interp[right_mask] = a_right * query_grid[right_mask] + b_right

				shifted[iy, ix, :] = y_interp.astype(np.float32)

		return shifted

	out = {k: _shift_cube(c, shift_positions) for k, c in out.items()}
	for k in out:
		out[k] = out[k] * float(v_scale if k == "V" else i_scale)
	return {k: c.astype(np.float32, copy=False) for k, c in out.items()}


class ModestData:
	"""Load, process and plot one MODEST scan: observed Stokes, SPINOR inversion and continuum.

	Attributes:
	    obs_stokes: Observed I, Q, U, V, ``(ny, nx, 112)``, continuum units, with Hinode's
	        signs (they match NICOLE's).
	    qs_rescale_factor: Factor that sets the mean quiet-Sun continuum to 1
	        (dimensionless; :data:`QUIET_SUN_REGION`, :data:`CONTINUUM_INDICES`).
	    prediction_stokes: The model input built by ``load_all``: ``obs_stokes`` times
	        ``qs_rescale_factor``.
	    inverted_profs: SPINOR's fitted I, Q, U, V, 250 wavelengths.
	    inverted_atmos: SPINOR atmosphere planes, ``(23, ny, nx)``.
	    spinor_atm: ``{"T", "Vlos", "Blos"} -> {log tau: map}`` in K, km/s and G.
	    wl: Observed wavelength axis (112 points), Quantity in Angstrom.
	    wl_inv: Axis of the inverted profiles (250 points).
	    circ_pol: Map of mean |V| / I.
	    mask: True where ``circ_pol`` is at most the threshold (weakly polarized pixels).
	"""

	def __init__(
		self,
		modest_dir: Union[Path, str] = "/scratchsan/observatorio/juagudeloo/MUISCA/data/hinode-MODEST/INV_560_AR11967/",
		circular_polarization_threshold: float = 1e-2,
	) -> None:
		"""Set paths and options; nothing is read until a ``load_*`` method is called.

		Args:
		    modest_dir: Folder of the MODEST scan (FITS files).
		    circular_polarization_threshold: Default threshold of mean |V| / I for the mask.
		"""
		self.modest_dir = Path(modest_dir)
		self.circular_polarization_threshold = circular_polarization_threshold

		# Data containers
		self.continuum: Optional[np.ndarray] = None
		self.obs_stokes: Optional[Dict[str, np.ndarray]] = None  # (ny, nx, nwl)
		self.qs_rescale_factor: Optional[float] = None
		self.prediction_stokes: Optional[Dict[str, np.ndarray]] = None
		self.inverted_profs: Optional[Dict[str, np.ndarray]] = None
		self.inverted_atmos: Optional[np.ndarray] = None  # (n_params, ny, nx)
		self.spinor_atm: Optional[Dict[str, Dict[float, np.ndarray]]] = None

		# Wavelength axes
		self.wl: Optional[u.Quantity] = None
		self.wl_inv: Optional[u.Quantity] = None

		# Diagnostics and masking
		self.circ_pol: Optional[np.ndarray] = None
		self.mask: Optional[np.ndarray] = None
		self.sample_pixels: Optional[Dict[str, Dict[str, float]]] = None

	# ------------------------------------------------------------------
	# Loading helpers
	# ------------------------------------------------------------------
	def load_continuum(self, filename: str = "continuum.fits") -> np.ndarray:
		"""Read the continuum map ``(ny, nx)`` from ``continuum.fits``.

		Args:
		    filename: File name inside ``modest_dir``.

		Returns:
		    The map, also stored in ``self.continuum``.

		Examples:
		    >>> ModestData().load_continuum().shape  # doctest: +SKIP
		    (390, 858)
		"""
		path = self.modest_dir / filename
		with fits.open(path) as hdul:
			self.continuum = hdul[0].data
		return self.continuum

	def load_obs_stokes(self, filename: str = "inverted_obs.1.fits") -> Dict[str, np.ndarray]:
		"""Read the observed Stokes cube.

		The file is ``(ny, nx, 4, 112)`` with the Stokes parameters in the order I, V, Q, U
		(verified against SPINOR's azimuth). The signs are kept: V gives B_LOS with SPINOR's
		polarity under the WFA, and Q and U follow NICOLE's azimuth convention.

		Args:
		    filename: File name inside ``modest_dir``.

		Returns:
		    ``{"I", "Q", "U", "V"}`` float32 cubes, also stored in ``self.obs_stokes``.

		Examples:
		    >>> ModestData().load_obs_stokes()["I"].shape  # doctest: +SKIP
		    (390, 858, 112)
		"""
		path = self.modest_dir / filename
		with fits.open(path) as hdul:
			cube = hdul[0].data  # (ny, nx, 4, nwl)
		self.obs_stokes = _stokes_from_cube(cube)
		return self.obs_stokes

	def load_inverted_profs(self, filename: str = "inverted_profs.1.fits") -> Dict[str, np.ndarray]:
		"""Read SPINOR's fitted profiles (250 wavelengths), in the same layout as the observed cube.

		Args:
		    filename: File name inside ``modest_dir``.

		Returns:
		    ``{"I", "Q", "U", "V"}`` float32 cubes, also stored in ``self.inverted_profs``.

		Examples:
		    >>> ModestData().load_inverted_profs()["V"].shape  # doctest: +SKIP
		    (390, 858, 250)
		"""
		path = self.modest_dir / filename
		with fits.open(path) as hdul:
			cube = hdul[0].data  # (ny, nx, 4, nwl_inv)
		self.inverted_profs = _stokes_from_cube(cube)
		return self.inverted_profs

	def load_inverted_atmos(self, filename: str = "inverted_atmos.fits") -> np.ndarray:
		"""Read the SPINOR 2D atmosphere planes ``(23, ny, nx)`` as float32.

		Args:
		    filename: File name inside ``modest_dir``.

		Returns:
		    The planes, also stored in ``self.inverted_atmos``. See
		    :meth:`build_spinor_atmosphere` for which plane is which.

		Examples:
		    >>> ModestData().load_inverted_atmos().shape  # doctest: +SKIP
		    (23, 390, 858)
		"""
		path = self.modest_dir / filename
		with fits.open(path) as hdul:
			self.inverted_atmos = hdul[0].data.astype(np.float32)
		return self.inverted_atmos

	def compute_wavelength_arrays(self) -> Tuple[u.Quantity, u.Quantity]:
		"""Set the observed (112-point) and inverted-profile (250-point) wavelength axes.

		Both come from the MODEST FITS header through :mod:`utils.hinode_wavelengths`, the
		single source of truth shared with the training side. There is no fallback on purpose.

		Returns:
		    ``(wl, wl_inv)`` as Quantities in Angstrom, also stored on the instance.

		Examples:
		    >>> wl, wl_inv = ModestData().compute_wavelength_arrays()  # doctest: +SKIP
		    >>> wl.size, wl_inv.size  # doctest: +SKIP
		    (112, 250)
		"""
		wl_min_abs, wl_max_abs, wl_ref = read_hinode_wavelength_metadata(self.modest_dir)
		wl_obs = hinode_wavelength_grid(N_WL_OBSERVED, self.modest_dir)
		wl_inv = hinode_wavelength_grid(N_WL_INVERTED, self.modest_dir)
		print(
			f"MODEST wavelength axis from FITS header: [{wl_min_abs:.4f}, {wl_max_abs:.4f}] Å (WLREF={wl_ref:.4f})"
		)

		self.wl = wl_obs * u.Angstrom
		self.wl_inv = wl_inv * u.Angstrom
		return self.wl, self.wl_inv

	def compute_qs_rescale_factor(self) -> float:
		"""Factor that sets the mean quiet-Sun continuum of the observed cube to 1.

		The training profiles are normalized to the HSRA continuum, so the observed cube is
		scaled to the same reference: one factor for the whole scan and every Stokes
		parameter, from the mean of I at :data:`CONTINUUM_INDICES` over
		:data:`QUIET_SUN_REGION`.

		Returns:
		    The factor (dimensionless), also stored in ``self.qs_rescale_factor``.

		Raises:
		    ValueError: If the observed Stokes are not loaded.

		Examples:
		    >>> m = ModestData()
		    >>> m.obs_stokes = {"I": np.full((100, 700, 8), 0.8)}
		    >>> round(m.compute_qs_rescale_factor(), 6)
		    1.25
		"""
		if self.obs_stokes is None:
			raise ValueError("Load observed Stokes before computing the quiet-Sun factor")
		y0, y1, x0, x1 = QUIET_SUN_REGION
		qs = self.obs_stokes["I"][y0:y1, x0:x1][..., list(CONTINUUM_INDICES)]
		self.qs_rescale_factor = float(1.0 / np.nanmean(qs))
		return self.qs_rescale_factor

	def compute_circular_polarization(self, epsilon: float = 1e-10) -> np.ndarray:
		"""Map of mean |V| / I over wavelength (dimensionless), with I floored at ``epsilon``.

		Args:
		    epsilon: Lower bound on I to avoid division by zero.

		Returns:
		    ``(ny, nx)`` map, also stored in ``self.circ_pol``.

		Raises:
		    ValueError: If observed Stokes are not loaded.

		Examples:
		    >>> m = ModestData()
		    >>> m.obs_stokes = {"I": np.ones((1, 1, 2)), "V": np.array([[[0.02, -0.04]]])}
		    >>> m.compute_circular_polarization().round(3).tolist()
		    [[0.03]]
		"""
		if self.obs_stokes is None:
			raise ValueError("Load observed Stokes before computing circular polarization")

		I_safe = np.maximum(self.obs_stokes["I"], epsilon)
		self.circ_pol = np.mean(np.abs(self.obs_stokes["V"]) / I_safe, axis=-1)
		return self.circ_pol

	def create_mask_from_circular_polarization(self, threshold: Optional[float] = None) -> np.ndarray:
		"""Boolean mask that is True for weakly polarized pixels (mean |V| / I at most the threshold).

		Args:
		    threshold: Threshold of mean |V| / I. Default: the instance's threshold (0.01).

		Returns:
		    ``(ny, nx)`` mask, also stored in ``self.mask``.

		Examples:
		    >>> m = ModestData()
		    >>> m.circ_pol = np.array([[0.005, 0.02]])
		    >>> m.create_mask_from_circular_polarization().tolist()
		    [[True, False]]
		"""
		if self.circ_pol is None:
			self.compute_circular_polarization()

		thr = threshold if threshold is not None else self.circular_polarization_threshold
		self.mask = self.circ_pol <= thr
		return self.mask

	def apply_mask_to_data(self) -> None:
		"""Set strongly polarized pixels (mask False) to NaN in every loaded product.

		Builds the mask first if needed.

		Examples:
		    >>> m = ModestData()
		    >>> m.obs_stokes = {"I": np.ones((1, 2, 3))}
		    >>> m.mask = np.array([[True, False]])
		    >>> m.apply_mask_to_data()
		    >>> np.isnan(m.obs_stokes["I"][0, :, 0]).tolist()
		    [False, True]
		"""
		if self.mask is None:
			self.create_mask_from_circular_polarization()

		if self.continuum is not None:
			self.continuum = self.continuum.copy()
			self.continuum[~self.mask] = np.nan

		def _mask_stokes(stokes: Optional[Dict[str, np.ndarray]]) -> Optional[Dict[str, np.ndarray]]:
			"""Copy of a Stokes dict with masked-out pixels set to NaN (``None`` passes through)."""
			if stokes is None:
				return None
			masked = {k: v.copy() for k, v in stokes.items()}
			for key in masked:
				masked[key][~self.mask] = np.nan
			return masked

		self.obs_stokes = _mask_stokes(self.obs_stokes)
		self.prediction_stokes = _mask_stokes(self.prediction_stokes)
		self.inverted_profs = _mask_stokes(self.inverted_profs)

		if self.inverted_atmos is not None:
			self.inverted_atmos = self.inverted_atmos.copy()
			self.inverted_atmos[:, ~self.mask] = np.nan

		if self.spinor_atm is not None:
			masked_spinor: Dict[str, Dict[float, np.ndarray]] = {}
			for param, tau_dict in self.spinor_atm.items():
				masked_spinor[param] = {}
				for tau, arr in tau_dict.items():
					masked_arr = arr.copy()
					masked_arr[~self.mask] = np.nan
					masked_spinor[param][tau] = masked_arr
			self.spinor_atm = masked_spinor

	# ------------------------------------------------------------------
	# Sampling and spinor reconstruction
	# ------------------------------------------------------------------
	def find_sample_pixels(self) -> Dict[str, Dict[str, float]]:
		"""Pick four diagnostic pixels: brightest and darkest continuum, strongest and weakest polarization.

		Returns:
		    ``{name: {"y", "x", "label"}}`` for ``max_continuum``, ``min_continuum``,
		    ``max_polarization`` and ``min_polarization``, also stored in
		    ``self.sample_pixels``.

		Raises:
		    ValueError: If the continuum is not loaded.

		Examples:
		    >>> m = ModestData()
		    >>> m.continuum = np.array([[1.0, 0.2], [1.3, 0.9]])
		    >>> m.circ_pol = np.array([[0.0, 0.3], [0.01, 0.02]])
		    >>> s = m.find_sample_pixels()
		    >>> (s["max_continuum"]["y"], s["max_continuum"]["x"]), (s["max_polarization"]["y"], s["max_polarization"]["x"])
		    ((1.0, 0.0), (0.0, 1.0))
		"""
		if self.continuum is None:
			raise ValueError("Continuum not loaded")
		if self.circ_pol is None:
			self.compute_circular_polarization()

		max_cont_idx = np.unravel_index(np.nanargmax(self.continuum), self.continuum.shape)
		min_cont_idx = np.unravel_index(np.nanargmin(self.continuum), self.continuum.shape)
		max_pol_idx = np.unravel_index(np.nanargmax(self.circ_pol), self.circ_pol.shape)
		min_pol_idx = np.unravel_index(np.nanargmin(self.circ_pol), self.circ_pol.shape)

		self.sample_pixels = {
			"max_continuum": {"y": float(max_cont_idx[0]), "x": float(max_cont_idx[1]), "label": "Max Continuum"},
			"min_continuum": {"y": float(min_cont_idx[0]), "x": float(min_cont_idx[1]), "label": "Min Continuum"},
			"max_polarization": {"y": float(max_pol_idx[0]), "x": float(max_pol_idx[1]), "label": "Max |Stokes V|"},
			"min_polarization": {"y": float(min_pol_idx[0]), "x": float(min_pol_idx[1]), "label": "Min |Stokes V|"},
		}
		return self.sample_pixels

	def build_spinor_atmosphere(
		self,
		tau_values: Tuple[float, float, float] = (-2.0, -0.8, 0.0),
		# 0-based planes of inverted_atmos.fits. Its header numbers them 1-based:
		# LGTRF=3,4,5 (the node log-tau values, constant -2.0/-0.8/0.0, so node order is
		# ascending), TEMPE=6,7,8, BFIEL=9,10,11, GAMMA=12,13,14, AZIMU=15,16,17,
		# VELOS=18,19,20, VMICI=21. Subtract one for numpy indexing; getting the first
		# node wrong reads the first node of the *next* parameter block instead (e.g.
		# BFIEL as temperature), which is silent because every plane is a plausible float.
		temp_indices: Tuple[int, int, int] = (5, 6, 7),
		vel_indices: Tuple[int, int, int] = (17, 18, 19),
		mag_field_indices: Tuple[int, int, int] = (8, 9, 10),
		gamma_indices: Tuple[int, int, int] = (11, 12, 13),
	) -> Dict[str, Dict[float, np.ndarray]]:
		"""Pick T, v_LOS and B_LOS at three log tau nodes out of the SPINOR planes.

		B_LOS is ``B cos(gamma)`` with gamma the inclination in degrees. The default plane
		indices follow the header of ``inverted_atmos.fits`` (1-based there): node log tau 3-5,
		TEMPE 6-8, BFIEL 9-11, GAMMA 12-14, AZIMU 15-17, VELOS 18-20, VMICI 21. Getting the
		first index wrong reads the next parameter block silently, because every plane is a
		plausible float.

		Args:
		    tau_values: The node log tau values, in the order of the planes.
		    temp_indices: 0-based planes of T (K).
		    vel_indices: 0-based planes of v_LOS (km/s, positive = redshift).
		    mag_field_indices: 0-based planes of |B| (G).
		    gamma_indices: 0-based planes of the inclination (degrees).

		Returns:
		    ``{"T", "Vlos", "Blos"} -> {log tau: (ny, nx) map}``, also stored in
		    ``self.spinor_atm``.

		Raises:
		    ValueError: If the atmosphere is not loaded.

		Examples:
		    >>> m = ModestData()
		    >>> m.inverted_atmos = np.zeros((23, 1, 1), np.float32)
		    >>> m.inverted_atmos[9] = 1000.0; m.inverted_atmos[12] = 60.0   # |B| and gamma at -0.8
		    >>> round(float(m.build_spinor_atmosphere()["Blos"][-0.8][0, 0]), 1)
		    500.0
		"""
		if self.inverted_atmos is None:
			raise ValueError("Load inverted atmosphere first")

		spinor: Dict[str, Dict[float, np.ndarray]] = {"T": {}, "Vlos": {}, "Blos": {}}
		for i, tau in enumerate(tau_values):
			spinor["T"][tau] = self.inverted_atmos[temp_indices[i]]
			spinor["Vlos"][tau] = self.inverted_atmos[vel_indices[i]]
			b_field = self.inverted_atmos[mag_field_indices[i]]
			gamma_deg = self.inverted_atmos[gamma_indices[i]]
			gamma_rad = np.deg2rad(gamma_deg)
			spinor["Blos"][tau] = b_field * np.cos(gamma_rad)

		self.spinor_atm = spinor
		return self.spinor_atm

	def extract_region(
		self, y_start: int, y_end: int, x_start: int, x_end: int
	) -> Dict[str, object]:
		"""Crop every loaded product to ``[y_start:y_end, x_start:x_end]`` (bounds on the observed grid).

		Args:
		    y_start: First row (scan y).
		    y_end: Row after the last.
		    x_start: First column (scan x).
		    x_end: Column after the last.

		Returns:
		    Dict with the cropped products that are loaded (``continuum``, ``obs_stokes``,
		    ``prediction_stokes``, ``inverted_profs``, ``inverted_atmos``, ``spinor_atm``,
		    ``mask``).

		Examples:
		    >>> m = ModestData()
		    >>> m.continuum = np.zeros((4, 6))
		    >>> m.obs_stokes = {"I": np.zeros((4, 6, 3))}
		    >>> r = m.extract_region(1, 3, 2, 5)
		    >>> r["obs_stokes"]["I"].shape, r["continuum"].shape
		    ((2, 3, 3), (2, 3))
		"""
		region: Dict[str, object] = {}

		def _crop_stokes_dict(stokes: Optional[Dict[str, np.ndarray]]) -> Optional[Dict[str, np.ndarray]]:
			"""Crop every cube of a Stokes dict."""
			return {k: v[y_start:y_end, x_start:x_end, :] for k, v in stokes.items()}

		if self.continuum is not None:
			region["continuum"] = self.continuum[y_start:y_end, x_start:x_end]
		if self.obs_stokes is not None:
			region["obs_stokes"] = _crop_stokes_dict(self.obs_stokes)
		if self.prediction_stokes is not None:
			region["prediction_stokes"] = _crop_stokes_dict(self.prediction_stokes)
		if self.inverted_profs is not None:
			region["inverted_profs"] = _crop_stokes_dict(self.inverted_profs)

		if self.inverted_atmos is not None:
			region["inverted_atmos"] = self.inverted_atmos[:, y_start:y_end, x_start:x_end]
		if self.spinor_atm is not None:
			sub_spinor: Dict[str, Dict[float, np.ndarray]] = {}
			for param, tau_dict in self.spinor_atm.items():
				sub_spinor[param] = {tau: arr[y_start:y_end, x_start:x_end] for tau, arr in tau_dict.items()}
			region["spinor_atm"] = sub_spinor
		if self.mask is not None:
			region["mask"] = self.mask[y_start:y_end, x_start:x_end]
		return region

	# ------------------------------------------------------------------
	# Plotting helpers
	# ------------------------------------------------------------------
	def _ensure_samples(self) -> Dict[str, Dict[str, float]]:
		"""Return the sample pixels, finding them first if needed."""
		if self.sample_pixels is None:
			self.find_sample_pixels()
		return self.sample_pixels

	def plot_continuum(
		self,
		save_path: Optional[Union[Path, str]] = None,
		x_center_fov_pixel: Optional[float] = None,
		y_center_fov_pixel: Optional[float] = None,
		disk_center: Optional[Tuple[float, float]] = None,
		arrow_params: Optional[Tuple[float, float, float, float]] = None,
	) -> None:
		"""Show the continuum map with the four sample pixels and optional FOV and disk-centre markers.

		Args:
		    save_path: Save the figure there (300 dpi) instead of showing it.
		    x_center_fov_pixel: Column of the field-of-view centre to mark.
		    y_center_fov_pixel: Row of the field-of-view centre to mark.
		    disk_center: ``(x, y)`` of the disk centre in pixels, marked if inside the map.
		    arrow_params: ``(x, y, dx, dy)`` of an arrow toward the disk centre, drawn when
		        it is outside the map.

		Raises:
		    ValueError: If the continuum is not loaded.

		Examples:
		    >>> modest.plot_continuum(save_path="figs/continuum.png")  # doctest: +SKIP
		"""
		if self.continuum is None:
			raise ValueError("Continuum not loaded")

		samples = self._ensure_samples()
		fig, ax = plt.subplots(1, 1, figsize=(10, 8))
		im = ax.imshow(self.continuum, cmap="gray", origin="lower")
		ax.set_title("MODEST Continuum")
		ax.set_xlabel("X [pixels]")
		ax.set_ylabel("Y [pixels]")

		if x_center_fov_pixel is not None and y_center_fov_pixel is not None:
			ax.plot(x_center_fov_pixel, y_center_fov_pixel, "b+", markersize=15, markeredgewidth=3, label="FOV center")

		if disk_center is not None:
			x_disk, y_disk = disk_center
			if 0 <= x_disk <= self.continuum.shape[1] and 0 <= y_disk <= self.continuum.shape[0]:
				ax.plot(x_disk, y_disk, "r+", markersize=15, markeredgewidth=3, label="Disk center")
			elif arrow_params is not None:
				ax.arrow(*arrow_params, head_width=20, head_length=20, fc="blue", ec="blue", linewidth=3,
						 label="Disk center")

		colors = ["red", "blue", "green", "orange"]
		markers = ["x", "o", "s", "^"]
		for i, (_, pixel_info) in enumerate(samples.items()):
			ax.plot(pixel_info["x"], pixel_info["y"], markers[i], color=colors[i], markersize=8, markeredgewidth=2,
					label=pixel_info["label"])

		divider = make_axes_locatable(ax)
		cax = divider.append_axes("right", size="5%", pad=0.05)
		plt.colorbar(im, cax=cax)
		ax.legend()
		plt.tight_layout()

		if save_path:
			Path(save_path).parent.mkdir(parents=True, exist_ok=True)
			plt.savefig(save_path, dpi=300, bbox_inches="tight")
			plt.close(fig)
		else:
			plt.show()
			plt.close(fig)

	def plot_stokes_profiles(
		self,
		stokes_data: Dict[str, np.ndarray],
		wl: Union[u.Quantity, np.ndarray],
		sample_wavelength_idx: int,
		stokes_labels: Tuple[str, str] = ("Stokes I", "Stokes V"),
		title: str = "Stokes Profiles",
		save_path: Optional[Union[Path, str]] = None,
	) -> None:
		"""Plot I and V of the four sample pixels (2 x 4 panels), marking one wavelength.

		Args:
		    stokes_data: Dict with ``"I"`` and ``"V"`` cubes ``(ny, nx, n_wl)``.
		    wl: Wavelength axis in Angstrom.
		    sample_wavelength_idx: Index of the wavelength to mark.
		    stokes_labels: Labels of the two rows.
		    title: Figure title.
		    save_path: Save the figure there instead of showing it.

		Examples:
		    >>> modest.plot_stokes_profiles(modest.obs_stokes, modest.wl, 50)  # doctest: +SKIP
		"""
		samples = self._ensure_samples()
		fig, axes = plt.subplots(2, 4, figsize=(16, 8))

		for i, (_, pixel_info) in enumerate(samples.items()):
			sample_x, sample_y = int(pixel_info["x"]), int(pixel_info["y"])
			profiles = [stokes_data["I"][sample_y, sample_x, :], stokes_data["V"][sample_y, sample_x, :]]
			for row, (profile, label) in enumerate(zip(profiles, stokes_labels)):
				ax = axes[row, i]
				ax.plot(wl, profile, "b-", linewidth=1.5)
				if not np.isnan(profile[sample_wavelength_idx]):
					ax.plot(wl[sample_wavelength_idx], profile[sample_wavelength_idx], "ro", markersize=6)
				ax.set_title(f"{label} - {pixel_info['label']}", fontsize=10)
				ax.set_ylabel("Intensity" if row == 0 else "Polarization")
				ax.set_xlabel("Wavelength [Angstrom]")
				ax.grid(True, alpha=0.3)

		plt.suptitle(title, fontsize=16)
		plt.tight_layout()
		if save_path:
			Path(save_path).parent.mkdir(parents=True, exist_ok=True)
			plt.savefig(save_path, dpi=300, bbox_inches="tight")
			plt.close(fig)
		else:
			plt.show()
			plt.close(fig)

	def plot_stokes_images(
		self,
		stokes_data: Dict[str, np.ndarray],
		wl: Union[u.Quantity, np.ndarray],
		sample_wavelength_idx: int,
		stokes_labels: Tuple[str, str] = ("Stokes I", "Stokes V"),
		title: str = "Stokes Parameters",
		save_path: Optional[Union[Path, str]] = None,
	) -> None:
		"""Show the I and V maps at one wavelength with the sample pixels marked.

		Args:
		    stokes_data: Dict with ``"I"`` and ``"V"`` cubes ``(ny, nx, n_wl)``.
		    wl: Wavelength axis in Angstrom.
		    sample_wavelength_idx: Index of the wavelength to show.
		    stokes_labels: Panel titles.
		    title: Figure title (the wavelength is appended).
		    save_path: Save the figure there instead of showing it.

		Examples:
		    >>> modest.plot_stokes_images(modest.obs_stokes, modest.wl, 50)  # doctest: +SKIP
		"""
		samples = self._ensure_samples()
		fig, axes = plt.subplots(1, 2, figsize=(18, 6))

		images = [stokes_data["I"][:, :, sample_wavelength_idx], stokes_data["V"][:, :, sample_wavelength_idx]]
		for col, (img, label) in enumerate(zip(images, stokes_labels)):
			ax = axes[col]

			valid = img[~np.isnan(img)]
			if valid.size > 0:
				if col == 0:
					vmin, vmax = np.quantile(valid, [0.05, 0.95])
				else:
					q1, q99 = np.quantile(valid, [0.01, 0.99])
					abs_max = np.max(np.abs([q1, q99]))
					vmin, vmax = -abs_max, abs_max
			else:
				vmin, vmax = (0, 1) if col == 0 else (-1, 1)

			im = ax.imshow(img, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
			ax.set_title(label, fontsize=12)
			ax.set_ylabel("Y [pixels]")
			ax.set_xlabel("X [pixels]")

			colors = ["red", "blue", "green", "orange"]
			markers = ["x", "o", "s", "^"]
			for i, (_, p_info) in enumerate(samples.items()):
				ax.plot(p_info["x"], p_info["y"], markers[i], color=colors[i], markersize=10, markeredgewidth=2,
						label=p_info["label"])

			if col == 0:
				ax.legend(loc="upper right", fontsize=8)

			divider = make_axes_locatable(ax)
			cax = divider.append_axes("right", size="5%", pad=0.05)
			plt.colorbar(im, cax=cax)

		wl_val = wl[sample_wavelength_idx].value if hasattr(wl, "unit") else wl[sample_wavelength_idx]
		plt.suptitle(f"{title} at lambda = {wl_val:.3f} Angstrom", fontsize=14)
		plt.tight_layout()

		if save_path:
			Path(save_path).parent.mkdir(parents=True, exist_ok=True)
			plt.savefig(save_path, dpi=300, bbox_inches="tight")
			plt.close(fig)
		else:
			plt.show()
			plt.close(fig)

	def plot_spinor_atmosphere(
		self,
		tau_values: Tuple[float, float, float] = (-2.0, -0.8, 0.0),
		save_dir: Optional[Union[Path, str]] = None,
	) -> None:
		"""Show SPINOR's T, v_LOS and B_LOS maps at three nodes (one figure per quantity).

		Args:
		    tau_values: The log tau nodes to show (keys of ``spinor_atm``).
		    save_dir: Save the figures there instead of showing them.

		Raises:
		    ValueError: If the SPINOR atmosphere has not been built.

		Examples:
		    >>> modest.plot_spinor_atmosphere(save_dir="figs/spinor")  # doctest: +SKIP
		"""
		if self.spinor_atm is None:
			raise ValueError("Build SPINOR atmosphere before plotting")

		samples = self._ensure_samples()
		colors = ["cyan", "magenta", "green", "red"]
		save_dir_path = Path(save_dir) if save_dir is not None else None

		def _plot_parameter(param_key: str, cmap: str, label: str, norm=None, cbar_label: str = "") -> None:
			"""Draw one quantity at the three nodes, with a symmetric range for signed ones."""
			fig, axes = plt.subplots(1, 3, figsize=(18, 5))
			for i, (ax, tau) in enumerate(zip(axes, tau_values)):
				data = self.spinor_atm[param_key][tau]
				valid = data[~np.isnan(data)]
				if valid.size > 0:
					if param_key == "T":
						vmin, vmax = np.quantile(valid, [0.05, 0.95])
					else:
						q1, q99 = np.quantile(valid, [0.01, 0.99])
						if np.abs(q1) > np.abs(q99):
							vmax = np.abs(q1)
						else:
							vmax = np.abs(q99)
						vmin = -vmax
				else:
					vmin, vmax = (-1, 1) if param_key != "T" else (0, 1)

				im = ax.imshow(data, cmap=cmap, origin="lower", norm=norm, vmin=None if norm else vmin,
							   vmax=None if norm else vmax)
				ax.set_title(f"log tau = {tau}")
				ax.set_xlabel("X [pixels]")
				ax.set_ylabel("Y [pixels]")
				for j, (_, pix) in enumerate(samples.items()):
					ax.plot(pix["x"], pix["y"], "x", color=colors[j], markersize=8, markeredgewidth=2)
				divider = make_axes_locatable(ax)
				cax = divider.append_axes("right", size="5%", pad=0.05)
				cbar = plt.colorbar(im, cax=cax)
				if cbar_label:
					cbar.set_label(cbar_label)
			plt.suptitle(label, fontsize=16)
			plt.tight_layout()
			if save_dir_path is not None:
				save_dir_path.mkdir(parents=True, exist_ok=True)
				plt.savefig(save_dir_path / f"spinor_{param_key}.png", dpi=300, bbox_inches="tight")
				plt.close(fig)
			else:
				plt.show()
				plt.close(fig)

		_plot_parameter("T", cmap="hot", label="SPINOR Temperature", cbar_label="K")
		_plot_parameter("Vlos", cmap="RdBu_r", label="SPINOR v_los", cbar_label="km/s")
		_plot_parameter(
			"Blos",
			cmap="PiYG",
			label="SPINOR B_los",
			norm=SymLogNorm(linthresh=1e-2, linscale=1.0, vmin=-1e3, vmax=1e3),
			cbar_label="G",
		)

	# ------------------------------------------------------------------
	# Orchestration
	# ------------------------------------------------------------------
	def get_sorted_tau_values(self, param_key: str = "T") -> Tuple[float, ...]:
		"""Sorted log tau nodes of one SPINOR quantity, used to check overlap with the model's grid.

		Args:
		    param_key: ``"T"``, ``"Vlos"`` or ``"Blos"``.

		Returns:
		    The nodes in increasing order.

		Raises:
		    ValueError: If the SPINOR atmosphere has not been built.
		    KeyError: For an unknown key.

		Examples:
		    >>> m = ModestData()
		    >>> m.spinor_atm = {"T": {0.0: None, -2.0: None, -0.8: None}}
		    >>> m.get_sorted_tau_values()
		    (-2.0, -0.8, 0.0)
		"""
		if self.spinor_atm is None:
			raise ValueError("SPINOR atmosphere not available")
		if param_key not in self.spinor_atm:
			raise KeyError(f"Unknown SPINOR key: {param_key}")
		return tuple(sorted(self.spinor_atm[param_key].keys()))

	def load_all(
		self,
		region_bounds: Optional[Tuple[int, int, int, int]] = None,
		apply_mask: bool = True,
		cache: ModestDataCache | None = None,
		use_cache: bool = True,
	) -> Dict[str, object]:
		"""Load every MODEST product, from the cache when possible, and build the model input.

		The products (observed cube, continuum, SPINOR inversion, polarization map) are read
		once, uncropped and unmasked, and stored in ``cache`` under a hash of the scan folder.
		The model input is the observed cube times :meth:`compute_qs_rescale_factor`, on the
		observed 0.32 arcsec grid. Then the polarization mask is applied if asked, and the
		region is cropped.

		Args:
		    region_bounds: ``(y_start, y_end, x_start, x_end)`` on the observed grid.
		        ``None`` returns the whole scene.
		    apply_mask: Set strongly polarized pixels to NaN (see
		        :meth:`create_mask_from_circular_polarization`).
		    cache: Cache for the products.
		    use_cache: Read and write ``cache`` when it is given.

		Returns:
		    Dict with the products, ``wl``, ``wl_inv``, ``qs_rescale_factor`` and
		    ``tau_values`` (sorted SPINOR nodes). With ``region_bounds`` the products are
		    those of :meth:`extract_region`.

		Examples:
		    >>> data = ModestData().load_all(apply_mask=False, cache=ModestDataCache())  # doctest: +SKIP
		"""
		cache_config = {
			"modest_dir": str(self.modest_dir.resolve()),
			"products": "observed_iquv",
		}

		cache_hash = None
		if use_cache and cache is not None:
			cache_hash = cache.make_config_hash(cache_config)
			if cache.exists(cache_hash):
				self._restore_snapshot(cache.load(cache_hash))
			else:
				# The cache stores uncropped, unmasked products.
				self._compute_all_products()
				cache.save(cache_hash, self._snapshot_payload(), config=cache_config)
		else:
			self._compute_all_products()

		self.compute_qs_rescale_factor()
		self.prediction_stokes = {k: v * np.float32(self.qs_rescale_factor) for k, v in self.obs_stokes.items()}
		if apply_mask:
			self.apply_mask_to_data()

		extra = {
			"wl": self.wl,
			"wl_inv": self.wl_inv,
			"qs_rescale_factor": self.qs_rescale_factor,
			"tau_values": self.get_sorted_tau_values("T"),
		}
		if region_bounds is not None:
			return self.extract_region(*region_bounds) | extra

		return {
			"continuum": self.continuum,
			"obs_stokes": self.obs_stokes,
			"prediction_stokes": self.prediction_stokes,
			"inverted_profs": self.inverted_profs,
			"inverted_atmos": self.inverted_atmos,
			"spinor_atm": self.spinor_atm,
			"mask": self.mask,
			"circ_pol": self.circ_pol,
			"sample_pixels": self.sample_pixels,
		} | extra

	def _compute_all_products(self) -> None:
		"""Read the observed cube, continuum and SPINOR inversion, and derive the polarization map."""
		self.load_continuum()
		self.load_obs_stokes()
		self.compute_wavelength_arrays()
		self.compute_circular_polarization()
		self.find_sample_pixels()
		self.load_inverted_profs()
		self.load_inverted_atmos()
		self.build_spinor_atmosphere()

	def _snapshot_payload(self) -> Dict[str, Any]:
		"""Dict of every product, as stored in the cache."""
		return {
			"continuum": self.continuum,
			"obs_stokes": self.obs_stokes,
			"inverted_profs": self.inverted_profs,
			"inverted_atmos": self.inverted_atmos,
			"spinor_atm": self.spinor_atm,
			"wl": self.wl,
			"wl_inv": self.wl_inv,
			"circ_pol": self.circ_pol,
			"mask": self.mask,
			"sample_pixels": self.sample_pixels,
		}

	def _restore_snapshot(self, payload: Dict[str, Any]) -> None:
		"""Set every product from a cached payload."""
		self.continuum = payload.get("continuum")
		self.obs_stokes = payload.get("obs_stokes")
		self.inverted_profs = payload.get("inverted_profs")
		self.inverted_atmos = payload.get("inverted_atmos")
		self.spinor_atm = payload.get("spinor_atm")
		self.wl = payload.get("wl")
		self.wl_inv = payload.get("wl_inv")
		self.circ_pol = payload.get("circ_pol")
		self.mask = payload.get("mask")
		self.sample_pixels = payload.get("sample_pixels")


def _stokes_from_cube(cube: np.ndarray) -> Dict[str, np.ndarray]:
	"""Split a MODEST ``(ny, nx, 4, n_wl)`` cube (order I, V, Q, U) into float32 Stokes cubes.

	Examples:
	    >>> cube = np.arange(4.0).reshape(1, 1, 4, 1)
	    >>> {k: float(v[0, 0, 0]) for k, v in _stokes_from_cube(cube).items()}
	    {'I': 0.0, 'Q': 2.0, 'U': 3.0, 'V': 1.0}
	"""
	return {key: cube[:, :, idx, :].astype(np.float32) for key, idx in (("I", 0), ("Q", 2), ("U", 3), ("V", 1))}
