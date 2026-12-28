"""Tests for marshsi.plume_vetting — contract enforcement and mask augmentation.

These tests cover the two pieces of behaviour added to defend against silently
producing all-NaN ``similarity_matrix`` inputs to ``scipy.optimize.linear_sum_assignment``:

1. ``plume_vetting_sfun._check_radiance_rows_valid`` logs a descriptive error and
   returns ``False`` when the caller's ``clouds_and_surface_water_mask`` lets a
   non-finite or all-zero radiance row through.
2. The per-sensor wrappers (``compute_emit`` / ``compute_prisma`` / ``compute_enmap``)
   build the mask required by ``compute``'s contract — non-finite and fill-value
   pixels in both the radiance and the CMF are flagged automatically.
"""
from unittest.mock import MagicMock

import numpy as np
import pytest
from affine import Affine
from georeader.geotensor import GeoTensor
from shapely.geometry import Polygon

import marshsi.plume_vetting as pv
from marshsi.plume_vetting_sfun import _check_radiance_rows_valid

# ── helper unit tests ───────────────────────────────────────────────────


class TestCheckRadianceRowsValid:
    """The helper returns a bool and logs an error; it no longer raises.

    A False return tells ``get_radiance_ratio`` to bail out (return None) so
    ``compute()`` can skip the offending polygon and continue with the rest —
    we'd rather diagnose which polygon broke the contract than abort the tile.
    """

    def test_passes_on_clean_array(self, caplog):
        arr = np.ones((5, 10))
        mock_logger = MagicMock()
        assert _check_radiance_rows_valid(arr, "A_data", logger=mock_logger) is True
        mock_logger.error.assert_not_called()

    def test_returns_false_on_nan_row(self):
        arr = np.ones((5, 10))
        arr[2, 3] = np.nan
        mock_logger = MagicMock()
        assert _check_radiance_rows_valid(arr, "A_data (target)", logger=mock_logger) is False
        mock_logger.error.assert_called_once()
        msg = mock_logger.error.call_args[0][0]
        assert "A_data (target)" in msg
        assert "1 non-finite row" in msg
        assert "0 all-zero row" in msg
        assert "clouds_and_surface_water_mask" in msg

    def test_returns_false_on_inf_row(self):
        arr = np.ones((3, 4))
        arr[1, 0] = np.inf
        mock_logger = MagicMock()
        assert _check_radiance_rows_valid(arr, "B_data (background)", logger=mock_logger) is False
        assert "non-finite row" in mock_logger.error.call_args[0][0]

    def test_returns_false_on_all_zero_row(self):
        arr = np.ones((4, 6))
        arr[0, :] = 0.0
        mock_logger = MagicMock()
        assert _check_radiance_rows_valid(arr, "B_data (background)", logger=mock_logger) is False
        msg = mock_logger.error.call_args[0][0]
        assert "1 all-zero row" in msg
        assert "0 non-finite row" in msg

    def test_counts_combined_non_finite_and_zero_rows(self):
        arr = np.ones((6, 5))
        arr[0, :] = 0.0
        arr[1, :] = 0.0
        arr[3, 2] = np.nan
        mock_logger = MagicMock()
        assert _check_radiance_rows_valid(arr, "X", logger=mock_logger) is False
        msg = mock_logger.error.call_args[0][0]
        assert "1 non-finite row" in msg
        assert "2 all-zero row" in msg
        assert "6 total" in msg

    def test_error_message_points_to_contract(self):
        arr = np.zeros((1, 3))
        mock_logger = MagicMock()
        _check_radiance_rows_valid(arr, "A_data", logger=mock_logger)
        assert "marshsi.plume_vetting.compute" in mock_logger.error.call_args[0][0]

    def test_default_logger_used_when_none(self):
        """Passing logger=None falls back to the module-level loguru logger
        (no exception raised, just a default-logged error)."""
        arr = np.zeros((1, 3))
        assert _check_radiance_rows_valid(arr, "A_data") is False


# ── compute() contract enforcement via a synthetic scene ───────────────


def _build_synthetic_scene(
    h: int = 40,
    w: int = 40,
    n_bands: int = 50,
    plume_origin: tuple[int, int] = (15, 15),
    plume_size: int = 6,
    rng_seed: int = 0,
):
    """Build a tiny in-memory scene: radiance, wavelengths, CMF, target signature, polygon.

    The scene uses an EPSG:32610 grid at (origin_x, origin_y) = (500000, 4000000)
    with 30 m resolution. Returns a dict with everything ``compute()`` needs.
    """
    rng = np.random.RandomState(rng_seed)

    # Wavelengths spanning 400-2500 nm so the fit window (2100-2440) is covered
    wavelengths = np.linspace(400.0, 2500.0, n_bands)

    # Radiance: small positive baseline + per-pixel structure so rows are non-degenerate
    radiance = 1.0 + 0.05 * rng.rand(h, w, n_bands)

    # CMF: high MF inside the plume polygon, low-level noise elsewhere.
    # Noise is needed because find_uniform_indices() in plume_vetting_sfun
    # flags any row/column with ≤2 unique values as "uniform" and masks it.
    transform = Affine(30.0, 0.0, 500000.0, 0.0, -30.0, 4000000.0)
    cmf_values = (5.0 * rng.rand(h, w)).astype(np.float32)  # |MF| < mf_threshold=30
    py, px = plume_origin
    cmf_values[py:py + plume_size, px:px + plume_size] = 500.0  # well above mf_threshold
    cmf = GeoTensor(
        cmf_values,
        transform=transform,
        crs="EPSG:32610",
        fill_value_default=-9999.0,
    )

    # Polygon in WGS84 covering the high-MF region.
    # Compute lon/lat for the plume corners. Easier to construct directly from
    # transform: pixel (col, row) → (x, y) = transform * (col, row).
    x0, y0 = transform * (px, py)
    x1, y1 = transform * (px + plume_size, py + plume_size)
    # Convert UTM zone-10 metres → lon/lat via pyproj
    from pyproj import Transformer
    t = Transformer.from_crs("EPSG:32610", "EPSG:4326", always_xy=True)
    lon0, lat0 = t.transform(x0, y0)
    lon1, lat1 = t.transform(x1, y1)
    polygon = Polygon([
        (min(lon0, lon1), min(lat0, lat1)),
        (min(lon0, lon1), max(lat0, lat1)),
        (max(lon0, lon1), max(lat0, lat1)),
        (max(lon0, lon1), min(lat0, lat1)),
    ])

    # Target signature: gentle dip across the fit window
    target_signature = np.ones(n_bands)
    fit_mask = (wavelengths >= 2100) & (wavelengths <= 2440)
    target_signature[fit_mask] = 0.5

    # Empty mask (caller asserts everything is valid)
    clouds_and_surface_water_mask = np.zeros((h, w), dtype=bool)

    return {
        "radiance": radiance,
        "wavelengths": wavelengths,
        "cmf": cmf,
        "clouds_and_surface_water_mask": clouds_and_surface_water_mask,
        "target_signature": target_signature,
        "polygons": [polygon],
    }


class TestComputeContractEnforcement:
    def test_unmask_fill_pixel_inside_polygon_skips_polygon_and_logs(self):
        scene = _build_synthetic_scene()
        # Plant a zero-radiance pixel (simulating un-substituted fill) inside the
        # polygon WITHOUT flagging it in the mask. compute() should log an
        # error from _check_radiance_rows_valid and return an empty dict
        # (this polygon was the only one, and it gets skipped).
        scene["radiance"][16, 16, :] = 0.0  # inside plume polygon

        mock_logger = MagicMock()
        result = pv.compute(
            radius=8,
            num_pts=4,
            min_polygon_size=0,
            random_seed=0,
            logger=mock_logger,
            **scene,
        )
        assert result == {}
        # The validator should have logged the contract violation
        assert mock_logger.error.call_count >= 1
        error_msgs = " ".join(c[0][0] for c in mock_logger.error.call_args_list)
        assert "A_data" in error_msgs or "B_data" in error_msgs
        assert "all-zero row" in error_msgs or "non-finite row" in error_msgs

    def test_unmask_nan_pixel_inside_polygon_skips_polygon_and_logs(self):
        scene = _build_synthetic_scene()
        scene["radiance"][16, 16, 5] = np.nan  # one NaN entry inside plume polygon

        mock_logger = MagicMock()
        result = pv.compute(
            radius=8,
            num_pts=4,
            min_polygon_size=0,
            random_seed=0,
            logger=mock_logger,
            **scene,
        )
        assert result == {}
        error_msgs = " ".join(c[0][0] for c in mock_logger.error.call_args_list)
        assert "non-finite row" in error_msgs

    def test_single_target_pixel_skips_polygon(self):
        """A one-pixel plume leaves no pair after the 50% cut: the polygon is skipped
        instead of raising IndexError on a scalar ratio."""
        mock_logger = MagicMock()
        result = pv.compute(
            radius=8,
            num_pts=4,
            min_polygon_size=0,
            random_seed=0,
            logger=mock_logger,
            **_build_synthetic_scene(plume_size=1),
        )
        assert result == {}
        warn_msgs = " ".join(c[0][0] for c in mock_logger.warning.call_args_list)
        assert "polygon skipped" in warn_msgs

    def test_masking_the_bad_pixel_lets_compute_run(self, recwarn):
        """When the caller correctly flags the bad pixel, the polygon is skipped
        cleanly inside get_radiance_ratio (returns None) and compute() returns
        a dict — no ValueError."""
        import warnings as _warnings

        from scipy.optimize import OptimizeWarning

        scene = _build_synthetic_scene()
        scene["radiance"][16, 16, :] = 0.0
        scene["clouds_and_surface_water_mask"][16, 16] = True

        # Synthetic radiance doesn't match the target signature well enough for
        # curve_fit to estimate a covariance — that's irrelevant here. We only
        # care that compute() doesn't raise a ValueError on the contract path.
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", OptimizeWarning)
            result = pv.compute(
                radius=8,
                num_pts=4,
                min_polygon_size=0,
                random_seed=0,
                **scene,
            )
        assert isinstance(result, dict)


# ── per-sensor mask augmentation: compute_emit ─────────────────────────


EMIT_MASK_BANDS_V001 = ["Cloud flag", "Cirrus flag", "Water flag", "Spacecraft Flag", "Dilated Cloud Flag",
                        "AOD550", "H2O (g cm-2)", "Aggregate Flag"]
EMIT_MASK_BANDS_V003 = ["Cloud Flag", "Cirrus Flag", "Water Flag", "Dilated Cloud Flag",
                        "SpecTf-Cloud Probability", "SpecTf-Cloud Flag", "SpecTf-Buffer Distance"]


def _mock_emit_image(rdn_raw: np.ndarray, wavelengths: np.ndarray, transform: Affine,
                     crs: str, l2a_mask: np.ndarray | None = None,
                     l2a_mask_raw: np.ndarray | None = None,
                     mask_bands: list[str] | None = None) -> MagicMock:
    """Build a MagicMock with the surface area of an EMITImage that compute_emit uses."""
    # compute_emit calls emit_image.load_raw(), then georeference(), and later
    # transposes data.values from (B, H, W) -> (H, W, B).
    data_values_bhw = np.transpose(rdn_raw, (2, 0, 1))
    data_geotensor = GeoTensor(
        data_values_bhw,
        transform=transform,
        crs=crs,
        fill_value_default=pv.EMIT_RADIANCE_FILL_VALUE,
    )

    emit_image = MagicMock()
    emit_image.load_raw.return_value = data_values_bhw
    emit_image.load.return_value = data_geotensor
    emit_image.wavelengths = wavelengths
    emit_image.filename = __file__

    # emit_image.georreference(arr, fill_value_default=...) -> GeoTensor
    def _georef(arr, fill_value_default=True):
        return GeoTensor(arr, transform=transform, crs=crs,
                         fill_value_default=fill_value_default)

    emit_image.georreference.side_effect = _georef

    if l2a_mask is not None:
        # v001 layout with the same boolean mask in every band.
        l2a_mask_raw = np.stack([l2a_mask.astype(np.uint8)] * len(EMIT_MASK_BANDS_V001), axis=-1)
        mask_bands = EMIT_MASK_BANDS_V001
    if l2a_mask_raw is not None:
        emit_image.nc_ds_l2amask = {"mask": l2a_mask_raw}
        emit_image.mask_bands = np.array(mask_bands)
    return emit_image


class TestComputeEmitMaskAugmentation:
    """compute_emit must build the right mask without calling the real LUT.

    We monkeypatch the inner ``compute`` to capture the mask it is called with
    instead of actually running plume vetting (which needs the LUT, fits, etc.).
    """

    def _patch_compute(self, monkeypatch):
        captured = {}

        def fake_compute(**kwargs):
            captured.update(kwargs)
            return {}

        monkeypatch.setattr(pv, "compute", fake_compute)
        return captured

    def _patch_target_signature(self, monkeypatch):
        # Skip the LUT path; compute_emit calls load_target_spectrum_mf internally.
        monkeypatch.setattr(
            pv, "load_target_spectrum_mf", lambda _img: np.ones(50)
        )

    def test_radiance_fill_pixels_are_masked(self, monkeypatch):
        captured = self._patch_compute(monkeypatch)
        self._patch_target_signature(monkeypatch)

        h, w, b = 20, 20, 50
        rdn = np.ones((h, w, b))
        rdn[3, 7, :] = pv.EMIT_RADIANCE_FILL_VALUE  # whole-pixel fill
        rdn[5, 5, 10] = pv.EMIT_RADIANCE_FILL_VALUE  # single-band fill triggers any-band rule
        transform = Affine(60.0, 0.0, 500000.0, 0.0, -60.0, 4000000.0)
        crs = "EPSG:32610"
        cmf = GeoTensor(np.zeros((h, w), dtype=np.float32),
                        transform=transform, crs=crs, fill_value_default=-9999.0)

        emit_image = _mock_emit_image(rdn, np.linspace(400, 2500, b), transform, crs)
        pv.compute_emit(emit_image, cmf, polygons=[], use_l2a_mask=False)

        mask = captured["clouds_and_surface_water_mask"]
        assert mask[3, 7] is np.True_ or mask[3, 7] == True  # noqa: E712
        assert mask[5, 5]
        # Pixels that are entirely clean stay unmasked
        assert not mask[0, 0]

    def test_radiance_nan_pixels_are_masked(self, monkeypatch):
        captured = self._patch_compute(monkeypatch)
        self._patch_target_signature(monkeypatch)

        h, w, b = 15, 15, 50
        rdn = np.ones((h, w, b))
        rdn[8, 8, 20] = np.nan
        transform = Affine(60.0, 0.0, 500000.0, 0.0, -60.0, 4000000.0)
        crs = "EPSG:32610"
        cmf = GeoTensor(np.zeros((h, w), dtype=np.float32),
                        transform=transform, crs=crs, fill_value_default=-9999.0)

        emit_image = _mock_emit_image(rdn, np.linspace(400, 2500, b), transform, crs)
        pv.compute_emit(emit_image, cmf, polygons=[], use_l2a_mask=False)

        assert captured["clouds_and_surface_water_mask"][8, 8]

    def test_cmf_fill_pixels_are_masked(self, monkeypatch):
        captured = self._patch_compute(monkeypatch)
        self._patch_target_signature(monkeypatch)

        h, w, b = 10, 10, 50
        rdn = np.ones((h, w, b))
        transform = Affine(60.0, 0.0, 500000.0, 0.0, -60.0, 4000000.0)
        crs = "EPSG:32610"
        cmf_vals = np.zeros((h, w), dtype=np.float32)
        cmf_vals[4, 4] = -9999.0  # explicit fill
        cmf_vals[6, 6] = np.nan
        cmf = GeoTensor(cmf_vals, transform=transform, crs=crs, fill_value_default=-9999.0)

        emit_image = _mock_emit_image(rdn, np.linspace(400, 2500, b), transform, crs)
        pv.compute_emit(emit_image, cmf, polygons=[], use_l2a_mask=False)

        mask = captured["clouds_and_surface_water_mask"]
        assert mask[4, 4]
        assert mask[6, 6]

    def test_use_l2a_mask_false_ignores_cloud_mask(self, monkeypatch):
        captured = self._patch_compute(monkeypatch)
        self._patch_target_signature(monkeypatch)

        h, w, b = 12, 12, 50
        rdn = np.ones((h, w, b))
        transform = Affine(60.0, 0.0, 500000.0, 0.0, -60.0, 4000000.0)
        crs = "EPSG:32610"
        cmf = GeoTensor(np.zeros((h, w), dtype=np.float32),
                        transform=transform, crs=crs, fill_value_default=-9999.0)

        # Cloud-flag every pixel in the L2A mask; the test asserts these are
        # ignored when use_l2a_mask=False.
        l2a_mask = np.ones((h, w), dtype=bool)
        emit_image = _mock_emit_image(rdn, np.linspace(400, 2500, b), transform, crs,
                                       l2a_mask=l2a_mask)

        pv.compute_emit(emit_image, cmf, polygons=[], use_l2a_mask=False)
        mask = captured["clouds_and_surface_water_mask"]
        # Mask should be all-False because no fill / NaN was injected and L2A is off.
        assert not mask.any()
        # georreference is still used for radiance orthorectification, but not
        # for the L2A cloud mask when use_l2a_mask=False.
        assert emit_image.georreference.call_count == 1

    def test_use_l2a_mask_true_includes_cloud_mask(self, monkeypatch):
        captured = self._patch_compute(monkeypatch)
        self._patch_target_signature(monkeypatch)

        h, w, b = 12, 12, 50
        rdn = np.ones((h, w, b))
        transform = Affine(60.0, 0.0, 500000.0, 0.0, -60.0, 4000000.0)
        crs = "EPSG:32610"
        cmf = GeoTensor(np.zeros((h, w), dtype=np.float32),
                        transform=transform, crs=crs, fill_value_default=-9999.0)

        l2a_mask = np.zeros((h, w), dtype=bool)
        l2a_mask[2, 3] = True
        l2a_mask[7, 9] = True
        emit_image = _mock_emit_image(rdn, np.linspace(400, 2500, b), transform, crs,
                                       l2a_mask=l2a_mask)

        pv.compute_emit(emit_image, cmf, polygons=[], use_l2a_mask=True)
        mask = captured["clouds_and_surface_water_mask"]
        assert mask[2, 3]
        assert mask[7, 9]
        # Other pixels remain unmasked (radiance / cmf are clean)
        assert not mask[0, 0]
        # Extra georreference call occurs for the L2A cloud mask when enabled.
        assert emit_image.georreference.call_count == 2

    def test_use_l2a_mask_selects_flags_by_label_on_v003(self, monkeypatch):
        captured = self._patch_compute(monkeypatch)
        self._patch_target_signature(monkeypatch)

        h, w, b = 12, 12, 50
        rdn = np.ones((h, w, b))
        transform = Affine(60.0, 0.0, 500000.0, 0.0, -60.0, 4000000.0)
        crs = "EPSG:32610"
        cmf = GeoTensor(np.zeros((h, w), dtype=np.float32),
                        transform=transform, crs=crs, fill_value_default=-9999.0)

        # One pixel per v003 band. Only Cloud, Cirrus and Water may reach the mask; the
        # Dilated Cloud flag (index 3, where v001 had Spacecraft) and the continuous
        # SpecTf-Cloud Probability (index 4, where v001 had Dilated Cloud) must not.
        l2a_mask_raw = np.zeros((h, w, len(EMIT_MASK_BANDS_V003)), dtype=np.float32)
        for band in range(len(EMIT_MASK_BANDS_V003)):
            l2a_mask_raw[band, band, band] = 0.7 if band == 4 else 1
        emit_image = _mock_emit_image(rdn, np.linspace(400, 2500, b), transform, crs,
                                       l2a_mask_raw=l2a_mask_raw, mask_bands=EMIT_MASK_BANDS_V003)

        pv.compute_emit(emit_image, cmf, polygons=[], use_l2a_mask=True)
        mask = captured["clouds_and_surface_water_mask"]
        assert [bool(mask[i, i]) for i in range(len(EMIT_MASK_BANDS_V003))] == [
            True, True, True, False, False, False, False
        ]
        assert mask.sum() == 3

    def test_use_l2a_mask_missing_flag_raises(self, monkeypatch):
        self._patch_compute(monkeypatch)
        self._patch_target_signature(monkeypatch)

        h, w, b = 6, 6, 50
        rdn = np.ones((h, w, b))
        transform = Affine(60.0, 0.0, 500000.0, 0.0, -60.0, 4000000.0)
        crs = "EPSG:32610"
        cmf = GeoTensor(np.zeros((h, w), dtype=np.float32),
                        transform=transform, crs=crs, fill_value_default=-9999.0)

        emit_image = _mock_emit_image(rdn, np.linspace(400, 2500, b), transform, crs,
                                       l2a_mask_raw=np.zeros((h, w, 2), dtype=np.uint8),
                                       mask_bands=["Cloud Flag", "Cirrus Flag"])

        with pytest.raises(ValueError, match="Water flag"):
            pv.compute_emit(emit_image, cmf, polygons=[], use_l2a_mask=True)


# ── in-place fill / non-finite replacement ─────────────────────────────


def _radiance_with_invalids(fill_value: float) -> np.ndarray:
    """(B, H, W) float32 cube with fill, below-fill, NaN and ±inf entries."""
    rng = np.random.RandomState(1)
    values = (1.0 + rng.rand(6, 5, 4)).astype(np.float32)
    values[:, 0, 0] = fill_value  # whole-pixel fill
    values[2, 1, 1] = fill_value  # single-band fill
    values[3, 1, 2] = fill_value - 5  # below fill (PRISMA only)
    values[1, 2, 2] = np.nan
    values[4, 3, 1] = np.inf
    values[0, 4, 3] = -np.inf
    return values


class TestZeroInvalidRadianceInplace:
    """The in-place routine matches the previous ``np.where`` logic of each wrapper."""

    def test_emit_matches_previous_logic(self):
        values = _radiance_with_invalids(pv.EMIT_RADIANCE_FILL_VALUE)
        rdn_raw = np.transpose(values.copy(), (1, 2, 0))
        old_invalid = (np.any(~np.isfinite(rdn_raw), axis=-1)
                       | np.any(rdn_raw == pv.EMIT_RADIANCE_FILL_VALUE, axis=-1))
        old_rdn = np.where(rdn_raw == pv.EMIT_RADIANCE_FILL_VALUE, 0, rdn_raw)
        # The previous EMIT code left non-finite values (masked pixels) as they were;
        # they are now zeroed too.
        old_rdn = np.where(np.isfinite(old_rdn), old_rdn, 0)

        rdn_invalid = pv._zero_invalid_radiance_inplace(values, pv.EMIT_RADIANCE_FILL_VALUE)

        np.testing.assert_array_equal(rdn_invalid, old_invalid)
        np.testing.assert_array_equal(np.transpose(values, (1, 2, 0)), old_rdn)
        assert values.dtype == np.float32

    def test_prisma_matches_previous_logic(self):
        values = _radiance_with_invalids(pv.PRISMA_RADIANCE_FILL_VALUE)
        old_values = values.astype(np.float64)
        old_invalid = np.any(~np.isfinite(old_values), axis=0) | np.any(
            old_values <= pv.PRISMA_RADIANCE_FILL_VALUE, axis=0
        )
        old_rdn = np.transpose(old_values, (1, 2, 0))
        old_rdn = np.where(np.isfinite(old_rdn), old_rdn, 0.0)
        old_rdn = np.where(old_rdn <= pv.PRISMA_RADIANCE_FILL_VALUE, 0.0, old_rdn)

        rdn_invalid = pv._zero_invalid_radiance_inplace(
            values, pv.PRISMA_RADIANCE_FILL_VALUE, fill_or_below=True
        )

        np.testing.assert_array_equal(rdn_invalid, old_invalid)
        np.testing.assert_array_equal(np.transpose(values, (1, 2, 0)), old_rdn)
        assert rdn_invalid[1, 2]  # below-fill value counts as fill

    def test_enmap_matches_previous_logic(self):
        fill_val = -32768.0
        values = _radiance_with_invalids(fill_val)
        rdn = np.transpose(values, (1, 2, 0)).astype(np.float64)
        old_invalid = np.any(~np.isfinite(rdn), axis=-1) | np.any(rdn == fill_val, axis=-1)
        rdn[rdn == fill_val] = 0.0
        old_rdn = np.where(~np.isfinite(rdn), 0.0, rdn)

        rdn_invalid = pv._zero_invalid_radiance_inplace(values, fill_val)

        np.testing.assert_array_equal(rdn_invalid, old_invalid)
        np.testing.assert_array_equal(np.transpose(values, (1, 2, 0)), old_rdn)
        assert not rdn_invalid[1, 2]  # below fill is not fill for EnMAP


# ── wrappers hand compute() one float32 cube ───────────────────────────


TRANSFORM_60M = Affine(60.0, 0.0, 500000.0, 0.0, -60.0, 4000000.0)
CRS_UTM10 = "EPSG:32610"


def _patch_compute(monkeypatch) -> dict:
    captured = {}

    def fake_compute(**kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(pv, "compute", fake_compute)
    return captured


def _zero_cmf(h: int, w: int) -> GeoTensor:
    return GeoTensor(np.zeros((h, w), dtype=np.float32), transform=TRANSFORM_60M,
                     crs=CRS_UTM10, fill_value_default=-9999.0)


class TestWrappersFloat32Radiance:
    def test_compute_emit_passes_float32(self, monkeypatch):
        captured = _patch_compute(monkeypatch)
        monkeypatch.setattr(pv, "load_target_spectrum_mf", lambda _img: np.ones(50))
        h, w, b = 8, 9, 50
        rdn = np.ones((h, w, b))  # float64 in, float32 out
        rdn[2, 3, 4] = pv.EMIT_RADIANCE_FILL_VALUE
        emit_image = _mock_emit_image(rdn, np.linspace(400, 2500, b), TRANSFORM_60M, CRS_UTM10)

        pv.compute_emit(emit_image, _zero_cmf(h, w), polygons=[])

        radiance = captured["radiance"]
        assert radiance.dtype == np.float32
        assert captured.get("work_dtype") is None  # EMIT: arithmetic stays float32, as before
        assert radiance.shape == (h, w, b)
        assert radiance[2, 3, 4] == 0
        assert np.all(radiance[2, 3, :4] == 1)
        assert captured["clouds_and_surface_water_mask"][2, 3]

    def test_compute_prisma_keeps_float64(self, monkeypatch):
        captured = _patch_compute(monkeypatch)
        h, w, b = 7, 6, 20
        rdn_hwb = 1.0 + np.random.RandomState(0).rand(h, w, b)
        rdn_hwb[1, 2, :] = pv.PRISMA_RADIANCE_FILL_VALUE
        rdn_hwb[3, 4, 5] = pv.PRISMA_RADIANCE_FILL_VALUE - 1
        rdn_hwb[5, 1, 7] = np.nan

        def fake_read_to_crs(data, lons, lats, resolution_dst, fill_value_default, dst_crs):
            # Like griddata.read_to_crs: float64 (B, H, W) output whatever the input dtype.
            return GeoTensor(np.transpose(data, (2, 0, 1)).astype(np.float64),
                             transform=TRANSFORM_60M, crs=dst_crs,
                             fill_value_default=fill_value_default)

        monkeypatch.setattr(pv.griddata, "read_to_crs", fake_read_to_crs)
        pi = MagicMock()
        pi.load_raw.return_value = np.transpose(rdn_hwb, (1, 0, 2))  # (column, row, band)
        pi.wavelength_swir = np.tile(np.linspace(2000, 2500, b), (w, 1))

        pv.compute_prisma(pi, _zero_cmf(h, w), polygons=[], target_signature=np.ones(b))

        radiance = captured["radiance"]
        mask = captured["clouds_and_surface_water_mask"]
        assert radiance.dtype == np.float64  # read_to_crs output kept: results as on main
        assert captured["work_dtype"] is np.float64
        assert radiance.shape == (h, w, b)
        assert np.all(np.isfinite(radiance))
        np.testing.assert_array_equal(np.argwhere(mask), [[1, 2], [3, 4], [5, 1]])
        assert np.all(radiance[1, 2] == 0)
        assert radiance[3, 4, 5] == 0 and radiance[5, 1, 7] == 0
        np.testing.assert_array_equal(radiance[~mask], rdn_hwb[~mask])

    def test_compute_enmap_passes_float32(self, monkeypatch):
        captured = _patch_compute(monkeypatch)
        h, w, b = 6, 5, 20
        fill_val = -32768.0
        values = 1.0 + np.random.RandomState(0).rand(b, h, w)  # float64, as load_product
        values[:, 0, 1] = fill_val
        values[3, 4, 2] = np.inf
        rpcs_inputs = []

        def fake_read_rpcs(input_npy, rpcs, dst_crs, resolution_dst_crs, fill_value_default):
            # Like read.read_rpcs: fresh output with the input dtype.
            rpcs_inputs.append(input_npy)
            return GeoTensor(input_npy.copy(), transform=TRANSFORM_60M, crs=dst_crs,
                             fill_value_default=fill_value_default)

        monkeypatch.setattr(pv.read, "read_rpcs", fake_read_rpcs)
        enmapi = MagicMock()
        enmapi.load_product.return_value = GeoTensor(values, transform=TRANSFORM_60M,
                                                     crs=CRS_UTM10, fill_value_default=fill_val)
        enmapi.wl_center = {"swir": np.linspace(2000, 2500, b)}

        pv.compute_enmap(enmapi, _zero_cmf(h, w), polygons=[], target_signature=np.ones(b))

        assert rpcs_inputs[0].dtype == np.float32
        radiance = captured["radiance"]
        mask = captured["clouds_and_surface_water_mask"]
        assert radiance.dtype == np.float32
        assert captured["work_dtype"] is np.float64
        assert radiance.shape == (h, w, b)
        np.testing.assert_array_equal(np.argwhere(mask), [[0, 1], [4, 2]])
        assert np.all(radiance[0, 1] == 0)
        assert radiance[4, 2, 3] == 0
        np.testing.assert_array_equal(
            radiance[~mask], np.transpose(values, (1, 2, 0))[~mask].astype(np.float32)
        )

    def test_compute_emit_leaves_raw_radiance_cache_untouched(self, monkeypatch):
        """Only the fresh orthorectified cube is modified, not the cached raw radiance."""
        from georeader import griddata

        captured = _patch_compute(monkeypatch)
        monkeypatch.setattr(pv, "load_target_spectrum_mf", lambda _img: np.ones(50))
        h, w, b = 6, 7, 50
        cache = np.ones((b, h, w), dtype=np.float32)  # load_raw() output, (C, H, W)
        cache[:, 1, 1] = pv.EMIT_RADIANCE_FILL_VALUE
        cache[3, 2, 4] = np.nan
        cache_before = cache.copy()

        rows, cols = np.mgrid[0:h, 0:w]
        glt = GeoTensor(np.stack([cols, rows]), transform=TRANSFORM_60M, crs=CRS_UTM10,
                        fill_value_default=-1)
        emit_image = MagicMock()
        emit_image.load_raw.return_value = cache
        emit_image.wavelengths = np.linspace(400, 2500, b)
        emit_image.georreference.side_effect = (
            lambda arr, fill_value_default=None: griddata.georreference(
                glt, arr, fill_value_default=fill_value_default)
        )

        pv.compute_emit(emit_image, _zero_cmf(h, w), polygons=[])

        np.testing.assert_array_equal(cache, cache_before)  # NaN compare equal here
        radiance = captured["radiance"]
        assert not np.shares_memory(radiance, cache)
        assert np.all(radiance[1, 1] == 0)
        assert radiance[2, 4, 3] == 0
        assert np.all(np.isfinite(radiance))
        assert captured["clouds_and_surface_water_mask"][[1, 2], [1, 4]].all()


# ── compute(): masks computed once per call ─────────────────────────────


def _pixel_box_polygon(transform: Affine, row: int, col: int, size: int) -> Polygon:
    """WGS84 polygon covering the pixels [row:row+size, col:col+size] of an EPSG:32610 grid."""
    from pyproj import Transformer

    t = Transformer.from_crs("EPSG:32610", "EPSG:4326", always_xy=True)
    x0, y0 = transform * (col, row)
    x1, y1 = transform * (col + size, row + size)
    lon0, lat0 = t.transform(x0, y0)
    lon1, lat1 = t.transform(x1, y1)
    return Polygon([(lon0, lat0), (lon0, lat1), (lon1, lat1), (lon1, lat0)])


class TestComputeMasksOncePerCall:
    def _scene_with_three_plumes(self):
        scene = _build_synthetic_scene(h=60, w=60, plume_origin=(10, 10), plume_size=6)
        transform = scene["cmf"].transform
        polygons = []
        for row, col in [(10, 10), (40, 15), (25, 45)]:
            scene["cmf"].values[row:row + 6, col:col + 6] = 500.0
            # Keep the in-plume radiance distinct per plume so pairs differ.
            scene["radiance"][row:row + 6, col:col + 6, :] *= 0.9
            polygons.append(_pixel_box_polygon(transform, row, col, 6))
        scene["polygons"] = polygons
        scene["clouds_and_surface_water_mask"][30:33, 30:33] = True
        return scene

    def test_masks_computed_once_and_match_per_polygon_masks(self, monkeypatch):
        """compute_masks runs once for N polygons, and get_radiance_ratio receives exactly
        the masks the previous per-polygon code built."""
        import warnings as _warnings

        from scipy.optimize import OptimizeWarning

        scene = self._scene_with_three_plumes()
        original_compute_masks = pv.compute_masks
        original_get_radiance_ratio = pv.get_radiance_ratio
        compute_masks_calls = []
        seen = []

        def counting_compute_masks(*args, **kwargs):
            compute_masks_calls.append(1)
            return original_compute_masks(*args, **kwargs)

        def checking_get_radiance_ratio(*args, **kwargs):
            combined_mask, background_mask = args[10], args[11]
            pol_idx = len(seen)
            # Previous behaviour: fresh masks per polygon, plus the other-plume exclusion.
            mf_values = args[4]
            old_combined, old_background = original_compute_masks(
                mf_values, 30,
                clouds_and_surface_water_mask=scene["clouds_and_surface_water_mask"],
            )
            exclusion = pv.compute_other_plumes_exclusion_mask(
                scene["polygons"], pol_idx, scene["cmf"]
            )
            old_background = old_background | exclusion.values.astype(bool)
            np.testing.assert_array_equal(combined_mask, old_combined)
            np.testing.assert_array_equal(background_mask, old_background)
            seen.append(background_mask)
            return original_get_radiance_ratio(*args, **kwargs)

        monkeypatch.setattr(pv, "compute_masks", counting_compute_masks)
        monkeypatch.setattr(pv, "get_radiance_ratio", checking_get_radiance_ratio)

        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", OptimizeWarning)
            result = pv.compute(radius=8, num_pts=4, random_seed=0, **scene)

        assert len(compute_masks_calls) == 1
        assert len(seen) == 3
        # Each polygon gets its own background mask (not shared or mutated across polygons).
        assert seen[0] is not seen[1] and seen[1] is not seen[2]
        assert sorted(result) == [0, 1, 2]

    def test_results_do_not_depend_on_mask_reuse(self, monkeypatch):
        """Same per-polygon scores as recomputing the masks for every polygon."""
        import warnings as _warnings

        from scipy.optimize import OptimizeWarning

        scene = self._scene_with_three_plumes()
        original_compute_masks = pv.compute_masks

        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", OptimizeWarning)
            new = pv.compute(radius=8, num_pts=4, random_seed=0, **scene)

            # Previous behaviour: masks recomputed (fresh arrays) before each polygon.
            original_get_radiance_ratio = pv.get_radiance_ratio

            def fresh_masks_get_radiance_ratio(*args, **kwargs):
                args = list(args)
                pol_idx = fresh_masks_get_radiance_ratio.calls
                fresh_masks_get_radiance_ratio.calls += 1
                combined, background = original_compute_masks(
                    args[4], 30,
                    clouds_and_surface_water_mask=scene["clouds_and_surface_water_mask"],
                )
                exclusion = pv.compute_other_plumes_exclusion_mask(
                    scene["polygons"], pol_idx, scene["cmf"]
                )
                args[10] = combined
                args[11] = background | exclusion.values.astype(bool)
                return original_get_radiance_ratio(*args, **kwargs)

            fresh_masks_get_radiance_ratio.calls = 0
            monkeypatch.setattr(pv, "get_radiance_ratio", fresh_masks_get_radiance_ratio)
            old = pv.compute(radius=8, num_pts=4, random_seed=0, **scene)

        assert sorted(new) == sorted(old) == [0, 1, 2]
        for pol_idx in new:
            assert new[pol_idx]["D_norm"] == old[pol_idx]["D_norm"]
            assert new[pol_idx]["alpha_con_len"] == old[pol_idx]["alpha_con_len"]
            np.testing.assert_array_equal(new[pol_idx]["ratio"], old[pol_idx]["ratio"])


@pytest.mark.filterwarnings("ignore::scipy.optimize.OptimizeWarning")
class TestWorkDtype:
    """A float32 cube with work_dtype=float64 scores exactly like the float64 cube."""

    def test_float32_cube_with_float64_work_dtype_matches_float64_cube(self):
        scene = TestComputeMasksOncePerCall()._scene_with_three_plumes()
        # Radiance exactly representable in float32 (as EnMAP's, which is float32 on disk).
        rdn64 = scene["radiance"].astype(np.float32).astype(np.float64)
        common = {k: v for k, v in scene.items() if k != "radiance"}

        ref = pv.compute(radiance=rdn64, random_seed=0, **common)
        new = pv.compute(radiance=rdn64.astype(np.float32), random_seed=0,
                         work_dtype=np.float64, **common)

        assert ref and set(ref) == set(new)
        for k in ref:
            assert new[k]["D_norm"] == ref[k]["D_norm"]
            assert new[k]["alpha_con_len"] == ref[k]["alpha_con_len"]
            np.testing.assert_array_equal(new[k]["ratio"], ref[k]["ratio"])

    def test_default_work_dtype_keeps_the_radiance_dtype(self, monkeypatch):
        scene = TestComputeMasksOncePerCall()._scene_with_three_plumes()
        rdn32 = scene["radiance"].astype(np.float32)
        common = {k: v for k, v in scene.items() if k != "radiance"}
        seen = []
        original = pv.get_radiance_ratio

        def spy(*args, **kwargs):
            seen.append(kwargs.get("work_dtype"))
            return original(*args, **kwargs)

        monkeypatch.setattr(pv, "get_radiance_ratio", spy)
        pv.compute(radiance=rdn32, random_seed=0, **common)

        assert seen and all(d is None for d in seen)
