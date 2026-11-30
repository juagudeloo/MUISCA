"""Normalization of the network targets (T, Vz, Bz per optical depth) and inputs (Stokes).

The network is trained on normalized quantities so that every target and every input
channel has a comparable scale:

* :class:`MhdNormalizer` normalizes each atmospheric parameter independently at every
  log(tau) node. Temperature uses a z-score; Vz is divided by its std ("centered");
  Bz is first compressed with ``asinh(Bz / B0_tau)``, where ``B0_tau`` is the 60th
  percentile of ``|Bz|`` at that node, and then divided by the std of the transformed
  values.
* :class:`StokesNormalizer` applies one global mean/std per Stokes parameter, over all
  pixels and wavelengths of the normalization steps.

Statistics are accumulated incrementally (Welford's algorithm) so whole simulation
steps never have to be in memory at once, and are stored as JSON next to the data
(``data/normalization_stats/``).

Examples:
    >>> import contextlib, io, tempfile
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> atm = {"T": 5000 + 100 * rng.standard_normal((4, 4, 2)),
    ...        "Vz": rng.standard_normal((4, 4, 2)),
    ...        "Bz": 50 * rng.standard_normal((4, 4, 2))}
    >>> norm = MhdNormalizer(n_tau=2, raw_values_dir=tempfile.mkdtemp())
    >>> norm.update(atm)
    >>> with contextlib.redirect_stdout(io.StringIO()):
    ...     _ = norm.finalize()
    >>> y = norm.transform(atm)["T"]          # (4, 4, 2), zero mean / unit std per node
    >>> bool(abs(y[..., 0].mean()) < 1e-6 and abs(y[..., 0].std() - 1) < 1e-6)
    True
"""
import numpy as np
from pathlib import Path
import json
import shutil
import tempfile
from typing import Dict, Any, Optional, List
import torch

class MhdNormalizer:
    """Per-optical-depth normalization of the atmospheric targets T, Vz and Bz.

    Each parameter is normalized independently at every log(tau) node, because the
    stratification is strong (T goes from ~4600 K at log tau = -2 to ~6400 K at 0), and a
    single global scale would let the deep layers dominate the loss.

    Transforms per node ``k``:

    * T ("standard"): ``(T - mean_k) / std_k``.
    * Vz ("centered"): ``Vz / std_k`` (no mean subtraction).
    * Bz ("asinh"): ``asinh(Bz / B0_k) / std_k`` with ``B0_k = P60(|Bz_k|)`` in gauss.
      asinh is linear for ``|Bz| << B0`` and logarithmic for ``|Bz| >> B0``, so quiet-Sun
      fields and kG fields both get usable resolution, and the sign is preserved.

    It also stores the global tail-weighting parameters used by the Huber tail loss:
    ``B0_weight_start = P90(|Bz|)``, ``B1_weight_saturation = P99.5(|Bz|)`` and
    ``huber_delta = 0.25 * B0_weight_start`` (all in gauss).

    Usage is ``update()`` for every step, then ``finalize()``, then ``save()``. Training
    and analysis just ``load()`` the JSON file.

    Note:
        The "centered" Vz transform does not subtract the mean, but ``denormalize``
        adds it back, so a round trip shifts Vz by ``+mean_k``. That is ≤ 0.03 km/s at
        log tau between -2 and 0, and up to ~0.7 km/s at the deepest nodes. This is a
        known issue, see ``tests/test_normalizer.py``.

    Examples:
        >>> import contextlib, io, tempfile
        >>> import numpy as np
        >>> atm = {"T": np.full((2, 2, 1), 5000.0), "Vz": np.zeros((2, 2, 1)),
        ...        "Bz": np.array([[[10.0], [-10.0]], [[100.0], [-100.0]]])}
        >>> norm = MhdNormalizer(n_tau=1, raw_values_dir=tempfile.mkdtemp())
        >>> norm.update(atm)
        >>> with contextlib.redirect_stdout(io.StringIO()):
        ...     stats = norm.finalize()
        >>> stats["T"][0]["mean"], stats["Bz"][0]["type"]
        (5000.0, 'asinh')
    """

    def __init__(self, n_tau: int = 21, epsilon: float = 1e-8, raw_values_dir: Optional[str] = None, bz_hist_bins: int = 4096):
        """Create an empty normalizer with one Welford accumulator per parameter and node.

        Args:
            n_tau: Number of optical depth nodes. The current grid has 45 (log tau from
                -3.0 to 1.4 in steps of 0.1).
            epsilon: Small constant added to every std to avoid division by zero.
            raw_values_dir: Directory where a temporary folder holds the raw ``|Bz|``
                values, one binary file per node, so the percentiles can be computed in
                ``finalize`` without keeping every value in RAM. ``None`` uses the
                system temp dir.
            bz_hist_bins: Number of linear histogram bins between 0 and ``max|Bz|`` used
                to estimate the ``|Bz|`` percentiles. More bins give more exact
                percentiles.
        """
        self.n_tau = n_tau
        self.epsilon = epsilon
        self.bz_hist_bins = int(bz_hist_bins)
        self.finalized = False
        self.final_stats = None
        self.logtau_values = None
        
        # Percentile-based transform scales and tail-loss parameters
        self.B0_transform_per_tau = None  # shape (n_tau,), transform scale per-τ
        self.B0_weight_start = None  # scalar, P90 for tail-weighting start
        # Which velocity the "Vz" statistics describe: "v_los" (= -Vz, nicole_tau500 steps)
        # or None (muram_legacy, or statistics written before this was recorded).
        self.velocity_target = None
        self.B1_weight_saturation = None  # scalar, P99.5 for tail-weighting saturation
        self.huber_delta = None  # scalar, Huber threshold = 0.25 * B0_weight_start
        
        # Initialize statistics for each parameter at each τ level
        self.stats = {}
        for param in ['T', 'Vz', 'Bz']:
            self.stats[param] = []
            for tau_idx in range(n_tau):
                self.stats[param].append({
                    'n': 0,
                    'mean': 0.0,
                    'M2': 0.0,
                    'tau_idx': tau_idx
                })
        
        # Raw Bz values are written to disk so the run does not accumulate them in RAM.
        base_dir = Path(raw_values_dir) if raw_values_dir is not None else None
        if base_dir is not None:
            base_dir.mkdir(parents=True, exist_ok=True)
        self._bz_raw_storage_dir = Path(
            tempfile.mkdtemp(
                prefix="mhd_bz_raw_",
                dir=str(base_dir) if base_dir is not None else None,
            )
        )
        self._bz_raw_paths = [self._bz_raw_storage_dir / f"bz_abs_tau_{tau_idx:03d}.bin" for tau_idx in range(n_tau)]
        self._bz_raw_sample_counts = [0 for _ in range(n_tau)]
        self._bz_abs_max = 0.0

    def _append_bz_raw_values(self, tau_idx: int, data_flat: np.ndarray) -> None:
        """Append ``|Bz|`` values of one node to its on-disk float32 buffer and track the maximum.

        Args:
            tau_idx: Index of the optical depth node.
            data_flat: 1D array of Bz values in gauss. The sign is dropped.
        """
        abs_values = np.asarray(np.abs(data_flat), dtype=np.float32)
        if abs_values.size == 0:
            return

        current_max = float(abs_values.max())
        if current_max > self._bz_abs_max:
            self._bz_abs_max = current_max

        self._bz_raw_sample_counts[tau_idx] += int(abs_values.size)
        with open(self._bz_raw_paths[tau_idx], "ab") as handle:
            abs_values.tofile(handle)

    def _iter_bz_raw_chunks(self, tau_idx: int, chunk_size: int = 1_000_000):
        """Yield the stored ``|Bz|`` values of one node from disk, in chunks.

        Args:
            tau_idx: Index of the optical depth node.
            chunk_size: Number of float32 values per yielded chunk.

        Yields:
            1D float32 arrays of ``|Bz|`` in gauss. Nothing is yielded if the node has
            no stored values.
        """
        path = self._bz_raw_paths[tau_idx]
        if not path.exists() or path.stat().st_size == 0:
            return

        with open(path, "rb") as handle:
            while True:
                chunk = np.fromfile(handle, dtype=np.float32, count=chunk_size)
                if chunk.size == 0:
                    break
                yield chunk

    @staticmethod
    def _percentile_from_histogram(counts: np.ndarray, edges: np.ndarray, percentile: float) -> float:
        """Estimate a percentile from a histogram by linear interpolation inside the bin.

        Args:
            counts: Histogram counts, shape ``(n_bins,)``.
            edges: Bin edges, shape ``(n_bins + 1,)``.
            percentile: Percentile in [0, 100].

        Returns:
            The estimated value, in the units of ``edges``. Returns 0.0 for an empty
            histogram.

        Examples:
            >>> import numpy as np
            >>> counts, edges = np.histogram(np.arange(100.0), bins=100, range=(0, 100))
            >>> round(MhdNormalizer._percentile_from_histogram(counts, edges, 60.0), 6)
            60.0
        """
        total = int(counts.sum())
        if total <= 0:
            return 0.0

        target = (percentile / 100.0) * total
        cumulative = np.cumsum(counts)
        bin_idx = int(np.searchsorted(cumulative, target, side="left"))
        bin_idx = min(bin_idx, len(counts) - 1)

        left_cumulative = int(cumulative[bin_idx - 1]) if bin_idx > 0 else 0
        bin_count = int(counts[bin_idx])
        left_edge = float(edges[bin_idx])
        right_edge = float(edges[bin_idx + 1])

        if bin_count <= 0 or right_edge <= left_edge:
            return left_edge

        fraction = (target - left_cumulative) / bin_count
        fraction = float(np.clip(fraction, 0.0, 1.0))
        return left_edge + fraction * (right_edge - left_edge)
        
    def update(self, od_data: dict):
        """Add one simulation step to the running per-node statistics.

        T and Vz go straight into Welford's running mean and M2. For Bz, the raw ``|Bz|``
        values are spilled to disk (for the percentiles in ``finalize``) and the running
        moments are taken on ``asinh(Bz)`` with a placeholder ``B0 = 1``. ``finalize``
        then replaces them with moments under the final ``B0``.

        Args:
            od_data: Dict with keys ``'T'`` (K), ``'Vz'`` (km/s) and ``'Bz'`` (G), each an
                array or astropy Quantity of shape ``(nx, ny, n_tau)``.

        Raises:
            RuntimeError: If the normalizer is already finalized.
            ValueError: If the last axis is not ``n_tau`` long.

        Examples:
            >>> import tempfile
            >>> import numpy as np
            >>> norm = MhdNormalizer(n_tau=1, raw_values_dir=tempfile.mkdtemp())
            >>> norm.update({"T": np.array([[[4000.0, ]], [[6000.0]]]),
            ...              "Vz": np.zeros((2, 1, 1)), "Bz": np.ones((2, 1, 1))})
            >>> norm.stats["T"][0]["n"], norm.stats["T"][0]["mean"]
            (2, 5000.0)
        """
        if self.finalized:
            raise RuntimeError("Cannot update finalized normalizer.")
        
        for param in ['T', 'Vz', 'Bz']:
            data = od_data[param].value if hasattr(od_data[param], 'value') else od_data[param]
            
            # Check shape
            if data.shape[2] != self.n_tau:
                raise ValueError(f"Expected {self.n_tau} τ levels, got {data.shape[2]}")
            
            # Process each τ level independently
            for tau_idx in range(self.n_tau):
                # Extract data at this τ level (nx, ny)
                data_tau = data[:, :, tau_idx]
                
                # Flatten to 1D
                data_flat = data_tau.ravel()
                
                # For Bz, collect raw values for percentile computation in finalize()
                # and apply asinh transform (with placeholder B0=1 for now, will rescale later)
                if param == 'Bz':
                    # Spill raw absolute values to disk so we do not retain them in RAM.
                    self._append_bz_raw_values(tau_idx, data_flat)
                    # Apply asinh with temporary B0=1; will be rescaled in finalize()
                    data_tau = np.arcsinh(data_flat)  # asinh(Bz) with implicit B0=1
                else:
                    data_tau = data_flat
                
                # Welford's algorithm for this τ level
                for x in data_tau:
                    self.stats[param][tau_idx]['n'] += 1
                    delta = x - self.stats[param][tau_idx]['mean']
                    self.stats[param][tau_idx]['mean'] += delta / self.stats[param][tau_idx]['n']
                    delta2 = x - self.stats[param][tau_idx]['mean']
                    self.stats[param][tau_idx]['M2'] += delta * delta2
    
    def finalize(self) -> Dict[str, List[Dict[str, Any]]]:
        """Turn the accumulated moments into per-node mean/std and the Bz transform scales.

        Steps:

        1. Build per-node histograms of the stored ``|Bz|`` values.
        2. ``B0_k = P60(|Bz_k|)``, plus the global tail parameters P90 and P99.5.
        3. Re-derive the Bz std under the final ``B0_k`` from the histogram, as
           ``sqrt(E[asinh(|Bz| / B0_k)^2])``. The mean is set to 0, because asinh is odd
           and the field is sign-symmetric. This is the fix of commit 4cb32af.
        4. Write ``final_stats`` (population std, i.e. ``M2 / n``).

        Calling it twice returns the cached result.

        Returns:
            Dict ``{param: [entry_per_node]}``, where each entry has ``tau_idx``,
            ``mean``, ``std``, ``n_samples`` and ``type`` (``'standard'`` for T,
            ``'centered'`` for Vz, ``'asinh'`` for Bz). Bz entries also carry
            ``B0_transform`` (G) and ``std_placeholder_b0``.

        Raises:
            ValueError: If no Bz values were collected.

        Examples:
            >>> import contextlib, io, tempfile
            >>> import numpy as np
            >>> norm = MhdNormalizer(n_tau=1, raw_values_dir=tempfile.mkdtemp())
            >>> norm.update({"T": np.array([[[4000.0]], [[6000.0]]]),
            ...              "Vz": np.zeros((2, 1, 1)), "Bz": np.array([[[5.0]], [[-5.0]]])})
            >>> with contextlib.redirect_stdout(io.StringIO()):
            ...     stats = norm.finalize()
            >>> stats["T"][0]["std"]
            1000.0
        """
        if self.finalized:
            return self.final_stats
        
        # Compute Bz percentiles for asinh scaling and tail loss
        print("\nComputing Bz percentile parameters from raw data...")
        if all(count == 0 for count in self._bz_raw_sample_counts):
            raise ValueError("No raw Bz data collected. Cannot compute percentiles.")

        hist_max = self._bz_abs_max if self._bz_abs_max > 0 else 1.0
        histogram_edges = np.linspace(0.0, hist_max, self.bz_hist_bins + 1, dtype=np.float64)
        per_tau_histograms = []
        global_histogram = np.zeros(self.bz_hist_bins, dtype=np.int64)

        for tau_idx in range(self.n_tau):
            tau_histogram = np.zeros(self.bz_hist_bins, dtype=np.int64)
            for chunk in self._iter_bz_raw_chunks(tau_idx):
                chunk_histogram, _ = np.histogram(chunk, bins=histogram_edges)
                tau_histogram += chunk_histogram.astype(np.int64, copy=False)
            per_tau_histograms.append(tau_histogram)
            global_histogram += tau_histogram
        
        # Global percentiles for tail loss (conservative defaults)
        self.B0_weight_start = float(self._percentile_from_histogram(global_histogram, histogram_edges, 90.0))
        self.B1_weight_saturation = float(self._percentile_from_histogram(global_histogram, histogram_edges, 99.5))
        self.huber_delta = 0.25 * self.B0_weight_start  # Huber threshold
        
        # Per-τ percentiles for asinh transform scaling
        self.B0_transform_per_tau = np.zeros(self.n_tau, dtype=np.float32)
        for tau_idx, tau_histogram in enumerate(per_tau_histograms):
            if self._bz_raw_sample_counts[tau_idx] > 0:
                self.B0_transform_per_tau[tau_idx] = float(
                    self._percentile_from_histogram(tau_histogram, histogram_edges, 60.0)
                )
            else:
                self.B0_transform_per_tau[tau_idx] = 1.0  # fallback

        self.B0_weight_start = self.B0_weight_start if self.B0_weight_start > self.epsilon else 1.0
        self.B1_weight_saturation = self.B1_weight_saturation if self.B1_weight_saturation > self.epsilon else 1.0
        self.B0_transform_per_tau = np.where(self.B0_transform_per_tau > self.epsilon, self.B0_transform_per_tau, 1.0)
        
        print(f"  Global B0_weight_start (P90):      {self.B0_weight_start:.2f} G")
        print(f"  Global B1_weight_saturation (P99.5): {self.B1_weight_saturation:.2f} G")
        print(f"  Huber delta:                        {self.huber_delta:.2f} G")
        print(f"  Per-τ B0_transform (P60) range:    [{self.B0_transform_per_tau.min():.2f}, {self.B0_transform_per_tau.max():.2f}] G")

        # Re-derive Bz's mean/std against the FINAL per-τ B0.
        #
        # update() accumulates the running moments on asinh(Bz) with a placeholder B0=1,
        # because the real B0 (the P60 of |Bz|) is only known here. normalize() then applies
        # asinh(Bz / B0) with the real B0 -- so without this step the stored std belongs to a
        # different transform than the one it scales, and it is ~3.5x too large. That made
        # the normalized target span only +/-1.15 instead of +/-4, and since denormalize
        # inverts through B0*sinh(y*std), it left the mapping violently stiff: at y=1.5,
        # dB/dy was ~23,000 G per unit, so the network only had to overshoot its training
        # range slightly to emit hundreds of kG. That is the blow-up the +/-10 kG clip in
        # denormalize() was put there to contain.
        #
        # No second pass over the data is needed: the per-τ histograms above already hold
        # the |Bz| distribution, and asinh is odd, so E[y] is ~0 for a sign-symmetric field
        # and E[y^2] follows from |Bz| alone. This reproduces a direct computation to 0.00%.
        hist_centers = 0.5 * (histogram_edges[:-1] + histogram_edges[1:])
        self._bz_rescaled_std = np.zeros(self.n_tau, dtype=np.float64)
        for tau_idx, tau_histogram in enumerate(per_tau_histograms):
            total = tau_histogram.sum()
            if total <= 0:
                self._bz_rescaled_std[tau_idx] = 1.0
                continue
            y2 = np.arcsinh(hist_centers / self.B0_transform_per_tau[tau_idx]) ** 2
            self._bz_rescaled_std[tau_idx] = float(np.sqrt((tau_histogram * y2).sum() / total))
        self._bz_rescaled_std = np.where(
            self._bz_rescaled_std > self.epsilon, self._bz_rescaled_std, 1.0
        )
        print(
            f"  Per-τ Bz std (vs final B0):        "
            f"[{self._bz_rescaled_std.min():.3f}, {self._bz_rescaled_std.max():.3f}]"
        )

        self.final_stats = {}
        for param in ['T', 'Vz', 'Bz']:
            self.final_stats[param] = []
            
            for tau_idx in range(self.n_tau):
                n = self.stats[param][tau_idx]['n']
                mean = self.stats[param][tau_idx]['mean']
                variance = self.stats[param][tau_idx]['M2'] / n if n > 1 else 0.0
                std = np.sqrt(variance)
                
                stats_entry = {
                    'tau_idx': tau_idx,
                    'mean': float(mean),
                    'std': float(std),
                    'n_samples': int(n),
                }
                
                if param == 'Bz':
                    stats_entry['type'] = 'asinh'
                    stats_entry['B0_transform'] = float(self.B0_transform_per_tau[tau_idx])
                    # Swap in the moments that match the actual transform (see the
                    # re-derivation above). asinh is odd and the field is sign-symmetric,
                    # so the mean is ~0 by construction; the placeholder-B0 value is kept
                    # for reference only.
                    stats_entry['std_placeholder_b0'] = float(std)
                    stats_entry['mean'] = 0.0
                    stats_entry['std'] = float(self._bz_rescaled_std[tau_idx])
                elif param == 'T':
                    stats_entry['type'] = 'standard'
                else:
                    stats_entry['type'] = 'centered'
                
                self.final_stats[param].append(stats_entry)
        
        self.finalized = True
        return self.final_stats

    def _cleanup_raw_storage(self) -> None:
        """Delete the temporary folder with the raw ``|Bz|`` buffers (called by ``save``)."""
        storage_dir = getattr(self, "_bz_raw_storage_dir", None)
        if storage_dir is not None and Path(storage_dir).exists():
            shutil.rmtree(storage_dir, ignore_errors=True)
    
    def transform(self, od_data: dict) -> dict:
        """Normalize T, Vz and Bz node by node (see the class docstring for each transform).

        Args:
            od_data: Dict with keys ``'T'`` (K), ``'Vz'`` (km/s) and ``'Bz'`` (G), each of
                shape ``(nx, ny, n_tau)``. Astropy Quantities are accepted.

        Returns:
            Dict with the same keys and shapes, float32, dimensionless.

        Raises:
            RuntimeError: If the normalizer is not finalized or loaded.

        Examples:
            >>> import contextlib, io, tempfile
            >>> import numpy as np
            >>> atm = {"T": np.array([[[4000.0]], [[6000.0]]]), "Vz": np.array([[[1.0]], [[-1.0]]]),
            ...        "Bz": np.array([[[5.0]], [[-5.0]]])}
            >>> norm = MhdNormalizer(n_tau=1, raw_values_dir=tempfile.mkdtemp())
            >>> norm.update(atm)
            >>> with contextlib.redirect_stdout(io.StringIO()):
            ...     _ = norm.finalize()
            >>> norm.transform(atm)["T"].ravel().round(3).tolist()
            [-1.0, 1.0]
        """
        if not self.finalized:
            raise RuntimeError("Normalizer not finalized. Call finalize() first.")
        
        normalized = {}
        
        for param in ['T', 'Vz', 'Bz']:
            data = od_data[param].value if hasattr(od_data[param], 'value') else od_data[param]
            
            # Initialize normalized array
            normalized_data = np.zeros_like(data, dtype=np.float32)
            
            # Normalize each τ level independently
            for tau_idx in range(self.n_tau):
                data_tau = data[:, :, tau_idx]
                
                # Apply asinh transform for Bz with per-τ scaling
                if param == 'Bz':
                    B0 = self.B0_transform_per_tau[tau_idx]
                    data_tau = np.arcsinh(data_tau / B0)
                
                # Get statistics for this τ level
                stats_tau = self.final_stats[param][tau_idx]
                
                # Normalize
                if stats_tau['type'] == 'standard':
                    normalized_data[:, :, tau_idx] = (data_tau - stats_tau['mean']) / (stats_tau['std'] + self.epsilon)
                elif stats_tau['type'] == 'centered':
                    normalized_data[:, :, tau_idx] = data_tau / (stats_tau['std'] + self.epsilon)
                elif stats_tau['type'] == 'asinh':
                    normalized_data[:, :, tau_idx] = (data_tau - stats_tau['mean']) / (stats_tau['std'] + self.epsilon)
            
            normalized[param] = normalized_data
        
        return normalized
    
    def denormalize(self, normalized_data: np.ndarray, param: str) -> np.ndarray:
        """Map normalized network outputs of one parameter back to physical units.

        For every node: ``x = y * std + mean``, and for Bz additionally
        ``Bz = B0 * sinh(x)``. The results are clipped to physical ranges for reporting:
        T to [3000, 15000] K, Vz to [-20, 20] km/s, Bz to [-10000, 10000] G.

        Args:
            normalized_data: Array of shape ``(n_pixels, n_tau)``.
            param: ``'T'``, ``'Vz'`` or ``'Bz'``.

        Returns:
            float32 array of the same shape, in K, km/s or G.

        Raises:
            RuntimeError: If the normalizer is not finalized or loaded.
            ValueError: If ``param`` is unknown.

        Note:
            For Vz this adds ``mean``, which ``transform`` never subtracted. See the
            class docstring.

        Examples:
            >>> import contextlib, io, tempfile
            >>> import numpy as np
            >>> atm = {"T": np.array([[[4000.0]], [[6000.0]]]), "Vz": np.zeros((2, 1, 1)),
            ...        "Bz": np.array([[[5.0]], [[-5.0]]])}
            >>> norm = MhdNormalizer(n_tau=1, raw_values_dir=tempfile.mkdtemp())
            >>> norm.update(atm)
            >>> with contextlib.redirect_stdout(io.StringIO()):
            ...     _ = norm.finalize()
            >>> norm.denormalize(np.array([[1.0], [-1.0]]), "T").ravel().tolist()
            [6000.0, 4000.0]
        """
        if not self.finalized:
            raise RuntimeError("Normalizer not finalized. Call finalize() first.")
        
        if param not in ['T', 'Vz', 'Bz']:
            raise ValueError(f"Unknown parameter: {param}")
        
        # Initialize output array
        denormalized = np.zeros_like(normalized_data, dtype=np.float32)
        
        # Denormalize each τ level independently
        for tau_idx in range(self.n_tau):
            stats_tau = self.final_stats[param][tau_idx]
            mean = stats_tau['mean']
            std = stats_tau['std']
            
            # Get normalized data for this τ level
            normalized_tau = normalized_data[:, tau_idx]
            
            # Denormalize: x = (x_norm * std) + mean
            denormalized_tau = (normalized_tau * std) + mean
            
            # For Bz, reverse the asinh transform: Bz = B0 * sinh(y)
            if param == 'Bz':
                B0 = self.B0_transform_per_tau[tau_idx]
                denormalized_tau = B0 * np.sinh(denormalized_tau)
            
            # Clip to reasonable ranges to avoid extreme outliers
            if param == 'T':
                denormalized_tau = np.clip(denormalized_tau, 3000, 15000)  # Temperature in K
            elif param == 'Vz':
                denormalized_tau = np.clip(denormalized_tau, -20, 20)  # Velocity in km/s
            elif param == 'Bz':
                denormalized_tau = np.clip(denormalized_tau, -10000, 10000)  # Magnetic field in G
            
            denormalized[:, tau_idx] = denormalized_tau
        
        return denormalized
    
    def save(self, filepath: str, logtau_values: Optional[List[float]] = None,
             velocity_target: Optional[str] = None):
        """Write the final statistics to JSON (version ``'3.0_asinh_per_tau'``) and clean up.

        Finalizes first if needed, writes ``final_stats``, ``B0_transform_per_tau``, the
        tail-loss parameters and optionally the log(tau) grid, deletes the temporary
        ``|Bz|`` buffers, and prints a summary.

        Args:
            filepath: Output JSON path. Parent folders are created.
            logtau_values: Optional log(tau) value of every node, stored rounded to 6
                decimals so loaders can check that the grid matches.
            velocity_target: The velocity the ``Vz`` statistics describe (``"v_los"`` for
                ``nicole_tau500``), stored so training can refuse statistics of another
                convention.

        Examples:
            >>> norm.save("data/normalization_stats/nicole_tau500/mhd_normalization.json",
            ...           logtau_values=np.arange(-3.0, 1.41, 0.1))  # doctest: +SKIP
        """
        if not self.finalized:
            print("Warning: Normalizer not finalized. Finalizing...")
            self.finalize()

        save_dict = {
            'final_stats': self.final_stats,
            'n_tau': self.n_tau,
            'epsilon': self.epsilon,
            'finalized': self.finalized,
            'version': '3.0_asinh_per_tau'
        }
        
        # Save asinh transform scale per-τ
        if self.B0_transform_per_tau is not None:
            save_dict['B0_transform_per_tau'] = [float(x) for x in self.B0_transform_per_tau.tolist()]
        
        # Save global tail-loss parameters
        if self.B0_weight_start is not None:
            save_dict['B0_weight_start'] = float(self.B0_weight_start)
            save_dict['B1_weight_saturation'] = float(self.B1_weight_saturation)
            save_dict['huber_delta'] = float(self.huber_delta)
        
        if logtau_values is not None:
            arr = np.asarray(logtau_values, dtype=np.float32)
            save_dict['logtau_values'] = [float(x) for x in np.round(arr, 6).tolist()]
        save_dict['bz_hist_bins'] = int(self.bz_hist_bins)
        if velocity_target is not None:
            save_dict['velocity_target'] = str(velocity_target)
        self.velocity_target = velocity_target

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(save_dict, f, indent=2)

        self._cleanup_raw_storage()
        
        print(f"Per-τ normalization statistics (asinh) saved to {filepath}")
        print(f"\nAsinh transform scale (B0_transform per-τ) range: "
              f"[{self.B0_transform_per_tau.min():.2f}, {self.B0_transform_per_tau.max():.2f}] G")
        print(f"Tail-loss parameters: B0_weight_start={self.B0_weight_start:.2f} G, "
              f"B1_weight_saturation={self.B1_weight_saturation:.2f} G, delta={self.huber_delta:.2f} G")
        print(f"\nStatistics summary (first/middle/last τ levels):")
        for param in ['T', 'Vz', 'Bz']:
            print(f"\n{param}:")
            n_levels = len(self.final_stats[param])
            if n_levels == 0:
                print("  (no τ levels available)")
                continue

            summary_indices = sorted({0, n_levels // 2, n_levels - 1})
            for tau_idx in summary_indices:
                stats = self.final_stats[param][tau_idx]
                print(f"  τ={tau_idx:2d}: mean={stats['mean']:8.4f}, std={stats['std']:7.4f}, n={stats['n_samples']:,}")
    
    def load(self, filepath: str):
        """Load statistics written by ``save`` (asinh versions 3.0 and 3.1 only).

        Args:
            filepath: Path to the JSON file.

        Returns:
            ``self``, so it can be chained: ``MhdNormalizer().load(path)``.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file uses the sign-log Bz transform (versions 1.0 or 2.0) or
                an unknown version.

        Examples:
            >>> norm = MhdNormalizer().load(
            ...     "data/normalization_stats/nicole_tau500/mhd_normalization.json")  # doctest: +SKIP
            >>> norm.n_tau  # doctest: +SKIP
            45
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Not found: {filepath}")
        
        with open(filepath, 'r') as f:
            save_dict = json.load(f)
        
        # Check version and enforce hard switch from sign-log to asinh
        version = save_dict.get('version', '1.0_global')
        if version in ['1.0_global', '2.0_per_tau']:
            raise ValueError(
                f"Loaded statistics use version {version} (sign-log Bz transform). "
                "Switch to asinh transform requires recomputing normalization statistics. "
                "Run: python scripts/compute_normalization_stats.py --clean_start --logtau_values <your_values>"
            )
        
        if version not in ['3.0_asinh_per_tau', '3.1_asinh_disk_bz']:
            raise ValueError(
                f"Unsupported normalization version: {version}. "
                "Expected version 3.0_asinh_per_tau or 3.1_asinh_disk_bz with asinh transform."
            )
        
        self.final_stats = save_dict['final_stats']
        self.n_tau = save_dict['n_tau']
        self.epsilon = save_dict.get('epsilon', 1e-8)
        self.finalized = save_dict.get('finalized', True)
        self.logtau_values = save_dict.get('logtau_values', None)
        self.velocity_target = save_dict.get('velocity_target', None)
        self.bz_hist_bins = int(save_dict.get('bz_hist_bins', self.bz_hist_bins))
        
        # asinh transform parameters
        B0_transform_values = save_dict.get('B0_transform_per_tau')
        if B0_transform_values is not None:
            self.B0_transform_per_tau = np.asarray(B0_transform_values, dtype=np.float32)
        
        # tail-loss parameters
        B0_weight_start = save_dict.get('B0_weight_start')
        B1_weight_saturation = save_dict.get('B1_weight_saturation')
        huber_delta = save_dict.get('huber_delta')
        if B0_weight_start is not None and B1_weight_saturation is not None and huber_delta is not None:
            self.B0_weight_start = float(B0_weight_start)
            self.B1_weight_saturation = float(B1_weight_saturation)
            self.huber_delta = float(huber_delta)

        
        print(f"Per-τ normalization statistics (asinh) loaded from {filepath}")
        print(f"Optical depth levels: {self.n_tau}")
        if self.B0_weight_start is not None:
            print(f"Bz tail-loss params: B0_weight_start={self.B0_weight_start:.2f} G, "
                  f"B1_weight_saturation={self.B1_weight_saturation:.2f} G, delta={self.huber_delta:.2f} G")
        
        return self
    
    def save_state(self, filepath: str):
        """Save the running (not yet finalized) accumulators so a long stats run can resume.

        Stores the Welford state, the ``|Bz|`` maximum, the sample counts and the paths of
        the on-disk ``|Bz|`` buffers, which must still exist when resuming.

        Args:
            filepath: Output JSON path.

        Raises:
            RuntimeError: If the normalizer is already finalized.

        Examples:
            >>> norm.save_state(".normalization_state/mhd_state.json")  # doctest: +SKIP
        """
        if self.finalized:
            raise RuntimeError("Cannot save state of finalized normalizer.")
        
        save_dict = {
            'stats': self.stats,
            'n_tau': self.n_tau,
            'epsilon': self.epsilon,
            'finalized': self.finalized,
            'version': '3.1_asinh_disk_bz',
            'bz_hist_bins': int(self.bz_hist_bins),
            'bz_abs_max': float(self._bz_abs_max),
            'bz_raw_sample_counts': [int(x) for x in self._bz_raw_sample_counts],
            'bz_raw_storage_dir': str(self._bz_raw_storage_dir),
            'bz_raw_paths': [str(path) for path in self._bz_raw_paths],
        }
        
        if self.logtau_values is not None:
            arr = np.asarray(self.logtau_values, dtype=np.float32)
            save_dict['logtau_values'] = [float(x) for x in np.round(arr, 6).tolist()]
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(save_dict, f, indent=2)
        
        print(f"Normalizer state saved to {filepath}")
        print(f"Progress: τ=0 processed {self.stats['T'][0]['n']:,} samples")
    
    def load_state(self, filepath: str):
        """Restore accumulators written by ``save_state`` and keep updating from there.

        Args:
            filepath: Path to the state JSON.

        Returns:
            ``self``.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the state uses the sign-log transform or an unknown version.

        Examples:
            >>> norm = MhdNormalizer(n_tau=45).load_state(".normalization_state/mhd_state.json")  # doctest: +SKIP
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Not found: {filepath}")
        
        with open(filepath, 'r') as f:
            save_dict = json.load(f)
        
        # Check version
        version = save_dict.get('version', '1.0_global')
        if version in ['1.0_global', '2.0_per_tau']:
            raise ValueError(
                f"Resume state uses version {version} (sign-log Bz transform). "
                "Cannot resume with asinh transform switch. "
                "Start fresh: python scripts/compute_normalization_stats.py --clean_start"
            )

        if version not in ['3.0_asinh_per_tau', '3.1_asinh_disk_bz']:
            raise ValueError(
                f"Unsupported resume state version: {version}. "
                "Expected version 3.0_asinh_per_tau or 3.1_asinh_disk_bz."
            )
        
        self.stats = save_dict['stats']
        self.n_tau = save_dict['n_tau']
        self.epsilon = save_dict.get('epsilon', 1e-8)
        self.finalized = save_dict.get('finalized', False)
        self.logtau_values = save_dict.get('logtau_values', None)
        self.bz_hist_bins = int(save_dict.get('bz_hist_bins', self.bz_hist_bins))
        self._bz_abs_max = float(save_dict.get('bz_abs_max', 0.0))
        self._bz_raw_sample_counts = [int(x) for x in save_dict.get('bz_raw_sample_counts', [0 for _ in range(self.n_tau)])]

        storage_dir = save_dict.get('bz_raw_storage_dir')
        raw_paths = save_dict.get('bz_raw_paths')
        if storage_dir is not None:
            new_storage_dir = Path(storage_dir)
            current_storage_dir = getattr(self, "_bz_raw_storage_dir", None)
            if current_storage_dir is not None and Path(current_storage_dir) != new_storage_dir and Path(current_storage_dir).exists():
                shutil.rmtree(current_storage_dir, ignore_errors=True)
            self._bz_raw_storage_dir = new_storage_dir
        if raw_paths is not None:
            self._bz_raw_paths = [Path(path) for path in raw_paths]
        
        print(f"Normalizer state loaded from {filepath}")
        print(f"Progress: τ=0 processed {self.stats['T'][0]['n']:,} samples")
        
        return self

# Stokes parameters the normalizer knows, in the order of the model input.
STOKES_KEYS = ("I", "Q", "U", "V")
# Polarization parameters: their mean is a physical zero, so they are only divided by their std.
POLARIZATION_KEYS = ("Q", "U", "V")


class StokesNormalizer:
    """Global normalization of the Stokes inputs, with one mean/std per parameter.

    The statistics run over every pixel and every wavelength of the normalization steps,
    so the shape of each profile and the relative amplitude between pixels are preserved.
    Only the overall scale changes: Stokes I (~1) and Q, U, V (~1e-3) end up with
    comparable magnitudes in the network input.

    I is a z-score, ``(I - mean_I) / (std_I + epsilon)``. Q, U and V are divided by their
    std without subtracting their mean (``S / (std_S + epsilon)``): their mean (~1e-6 of
    the HSRA continuum) is a physical zero, not an offset. Any subset of I, Q, U, V can be
    accumulated; the statistics hold the parameters that were given.

    Examples:
        >>> import numpy as np
        >>> norm = StokesNormalizer()
        >>> norm.update({"I": np.array([0.8, 1.0, 1.2]), "V": np.array([-1e-3, 0.0, 1e-3])})
        >>> stats = norm.finalize()
        >>> round(stats["I"]["mean"], 6), round(stats["V"]["std"], 6)
        (1.0, 0.000816)
    """

    def __init__(self):
        """Create empty Welford accumulators (one per Stokes parameter, added on first update)."""
        self.stats = {}
        self.finalized = False
        self.final_stats = None
        # Degradation of the profiles the statistics were computed on (the PSF settings of
        # TrainingConfig), or None if the file has no record.
        self.degradation = None

    def update(self, stokes_dict):
        """Add one simulation step to the running mean/M2 of every Stokes parameter given.

        Each step is merged in one vectorized pass (Chan et al.'s pairwise update of the
        Welford accumulators, float64), which equals the element-by-element update.

        Args:
            stokes_dict: Dict with any of ``'I'``, ``'Q'``, ``'U'``, ``'V'`` (arrays of any
                shape, usually ``(nx, ny, n_wl)``, continuum-normalized, dimensionless).
                Other keys are ignored.

        Raises:
            RuntimeError: If already finalized.
            ValueError: If the dict has none of I, Q, U, V.

        Examples:
            >>> import numpy as np
            >>> norm = StokesNormalizer()
            >>> norm.update({"I": np.ones((2, 3)), "V": np.zeros((2, 3))})
            >>> norm.stats["I"]["n"]
            6
        """
        if self.finalized:
            raise RuntimeError("Cannot update finalized normalizer.")
        keys = [k for k in STOKES_KEYS if k in stokes_dict]
        if not keys:
            raise ValueError("The Stokes dict has none of I, Q, U, V.")
        for key in keys:
            value = stokes_dict[key]
            data = np.asarray(value.value if hasattr(value, "value") else value, dtype=np.float64).ravel()
            n_b = int(data.size)
            if n_b == 0:
                continue
            mean_b = float(data.mean())
            m2_b = float(((data - mean_b) ** 2).sum())
            acc = self.stats.setdefault(key, {'n': 0, 'mean': 0.0, 'M2': 0.0})
            n_a = int(acc['n'])
            n = n_a + n_b
            delta = mean_b - acc['mean']
            acc['mean'] = float(acc['mean'] + delta * n_b / n)
            acc['M2'] = float(acc['M2'] + m2_b + delta * delta * n_a * n_b / n)
            acc['n'] = n

    def finalize(self):
        """Compute the final mean and population std (``sqrt(M2 / n)``) of each parameter.

        Returns:
            ``{key: {'mean', 'std', 'n_samples'}}`` for every accumulated parameter, in
            I, Q, U, V order. A second call returns the same dict.

        Examples:
            >>> import numpy as np
            >>> norm = StokesNormalizer()
            >>> norm.update({"I": np.array([1.0, 3.0]), "V": np.array([0.0, 0.0])})
            >>> norm.finalize()["I"]
            {'mean': 2.0, 'std': 1.0, 'n_samples': 2}
        """
        if self.finalized:
            return self.final_stats

        self.final_stats = {}
        for key in [k for k in STOKES_KEYS if k in self.stats]:
            n = self.stats[key]['n']
            mean = self.stats[key]['mean']
            std = np.sqrt(self.stats[key]['M2'] / n)
            self.final_stats[key] = {'mean': float(mean), 'std': float(std), 'n_samples': int(n)}

        self.finalized = True
        return self.final_stats

    def save(self, filepath, degradation: Optional[dict] = None):
        """Write ``final_stats`` to JSON, finalizing first if needed, and print a summary.

        Args:
            filepath: Output JSON path. Parent folders are created.
            degradation: The PSF settings of the profiles (``_degradation_signature`` of the
                training configuration), stored under ``"_degradation"`` so training can
                refuse statistics of differently degraded profiles.

        Examples:
            >>> norm.save("data/normalization_stats/nicole_tau500/stokes_normalization.json")  # doctest: +SKIP
        """
        if not self.finalized:
            print("Warning: Normalizer not finalized. Finalizing...")
            self.finalize()

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        payload = dict(self.final_stats)
        if degradation is not None:
            payload["_degradation"] = degradation
        self.degradation = degradation
        with open(filepath, 'w') as f:
            json.dump(payload, f, indent=2)

        print(f"Stokes normalization statistics saved to {filepath}")
        for key, stats in self.final_stats.items():
            print(f"  {key}: mean={stats['mean']:10.3e}, std={stats['std']:9.3e}, n={stats['n_samples']:,}")

    def load(self, filepath):
        """Load ``final_stats`` written by ``save`` and mark the normalizer finalized.

        Args:
            filepath: Path to the JSON file.

        Returns:
            ``self``.

        Raises:
            FileNotFoundError: If the file does not exist.

        Examples:
            >>> norm = StokesNormalizer().load(
            ...     "data/normalization_stats/nicole_tau500/stokes_normalization.json")  # doctest: +SKIP
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Not found: {filepath}")

        with open(filepath, 'r') as f:
            self.final_stats = json.load(f)
        self.degradation = self.final_stats.pop("_degradation", None)

        self.finalized = True
        print(f"Stokes normalization statistics loaded from {filepath}")
        return self

    def denormalize(self, key: str, values):
        """Undo :meth:`transform` for one parameter: ``values * std`` (+ ``mean`` for I).

        Args:
            key: ``'I'``, ``'Q'``, ``'U'`` or ``'V'``.
            values: Normalized values (any shape).

        Returns:
            The values in continuum units. ``epsilon`` is not added back (relative error
            ~1e-8 / std).

        Raises:
            RuntimeError: If not finalized or loaded.

        Examples:
            >>> import numpy as np
            >>> norm = StokesNormalizer()
            >>> norm.update({"I": np.array([1.0, 3.0]), "V": np.array([-1.0, 1.0])})
            >>> _ = norm.finalize()
            >>> float(norm.denormalize("I", np.array(1.0))), float(norm.denormalize("V", np.array(1.0)))
            (3.0, 1.0)
        """
        if not self.finalized:
            raise RuntimeError("Normalizer not finalized.")
        stats = self.final_stats[key]
        offset = 0.0 if key in POLARIZATION_KEYS else stats['mean']
        return np.asarray(values) * stats['std'] + offset

    def transform(self, stokes_dict: dict, epsilon: float = 1e-8) -> dict:
        """Normalize every Stokes parameter that has statistics: I as a z-score, Q, U, V by their std.

        Args:
            stokes_dict: Dict with any of ``'I'``, ``'Q'``, ``'U'``, ``'V'`` (arrays or
                Quantities of any shape). Other keys, and parameters without statistics,
                are ignored and are **not** returned.
            epsilon: Added to the std to avoid division by zero.

        Returns:
            Dict with the normalized parameters, same shapes as the input.

        Raises:
            RuntimeError: If not finalized or loaded.

        Examples:
            >>> import numpy as np
            >>> norm = StokesNormalizer()
            >>> norm.update({"I": np.array([1.0, 3.0]), "V": np.array([-1.0, 1.0])})
            >>> _ = norm.finalize()
            >>> norm.transform({"I": np.array([3.0]), "V": np.array([0.5])})["V"].round(6).tolist()
            [0.5]
        """
        if not self.finalized:
            raise RuntimeError("Normalizer not finalized. Call finalize() first.")

        normalized = {}
        for key in STOKES_KEYS:
            if key not in stokes_dict or key not in self.final_stats:
                continue
            data = stokes_dict[key].value if hasattr(stokes_dict[key], 'value') else stokes_dict[key]
            std = self.final_stats[key]['std']
            offset = 0.0 if key in POLARIZATION_KEYS else self.final_stats[key]['mean']
            normalized[key] = (data - offset) / (std + epsilon)

        return normalized

    def inverse_transform(self, predictions: np.ndarray, param_order: Optional[list] = None) -> dict:
        """Undo ``transform`` for flattened profiles stacked side by side.

        Args:
            predictions: Array of shape ``(n_samples, n_params * n_wl)``, with the blocks
                in ``param_order``.
            param_order: Key of each block, in order. Defaults to the parameters with
                statistics, in I, Q, U, V order.

        Returns:
            Dict ``{key: (n_samples, n_wl)}`` (see :meth:`denormalize`).

        Raises:
            RuntimeError: If not finalized or loaded.

        Examples:
            >>> import numpy as np
            >>> norm = StokesNormalizer()
            >>> norm.update({"I": np.array([1.0, 3.0]), "V": np.array([-1.0, 1.0])})
            >>> _ = norm.finalize()
            >>> out = norm.inverse_transform(np.array([[1.0, 0.0]]))
            >>> out["I"].tolist(), out["V"].tolist()
            ([[3.0]], [[0.0]])
        """
        if not self.finalized:
            raise RuntimeError("Normalizer not finalized.")

        if param_order is None:
            param_order = [k for k in STOKES_KEYS if k in self.final_stats]
        n_params = len(param_order)
        n_features_per_param = predictions.shape[1] // n_params
        return {
            key: self.denormalize(key, predictions[:, i * n_features_per_param:(i + 1) * n_features_per_param])
            for i, key in enumerate(param_order)
        }

    def save_state(self, filepath: str):
        """Save the running accumulators (version ``'1.0_stokes'``) so a stats run can resume.

        Args:
            filepath: Output JSON path.

        Raises:
            RuntimeError: If already finalized.

        Examples:
            >>> norm.save_state(".normalization_state/stokes_state.json")  # doctest: +SKIP
        """
        if self.finalized:
            raise RuntimeError("Cannot save state of finalized normalizer.")
        
        save_dict = {
            'stats': self.stats,
            'finalized': self.finalized,
            'version': '1.0_stokes'
        }
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(save_dict, f, indent=2)
        
        print(f"Stokes normalizer state saved to {filepath}")
        for key, acc in self.stats.items():
            print(f"Progress: {key} processed {acc['n']:,} samples")
    
    def load_state(self, filepath: str):
        """Restore accumulators written by ``save_state``.

        Args:
            filepath: Path to the state JSON.

        Returns:
            ``self``.

        Raises:
            FileNotFoundError: If the file does not exist.

        Examples:
            >>> norm = StokesNormalizer().load_state(".normalization_state/stokes_state.json")  # doctest: +SKIP
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Not found: {filepath}")

        with open(filepath, 'r') as f:
            save_dict = json.load(f)

        self.stats = save_dict['stats']
        self.finalized = save_dict.get('finalized', False)
        
        print(f"Stokes normalizer state loaded from {filepath}")
        for key, acc in self.stats.items():
            print(f"Progress: {key} processed {acc['n']:,} samples")
        
        return self