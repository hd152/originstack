"""Finishing by hand after the stretch (src/finish.py): detail, curves, saturation, single colours."""
import functools

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter

from src import finish as fin
from src.debayer import luminance
from src.io_fits import render_preview_rgb_float

SKY, NOISE = 400.0, 25.0


def _shown(linear):
    """A stretch: linear counts to [0, 1], the sky dark and the highlights squeezed."""
    x = np.arcsinh(np.clip((linear - (SKY - 60)) / 6000, 0, None) * 40) / np.arcsinh(40)
    return np.clip(x, 0, 1).astype(np.float32)


def _rgb(plane):
    return np.repeat(plane[..., None], 3, axis=-1).astype(np.float32)


@functools.lru_cache(maxsize=2)
def _scene(photon=True, n=600):
    """(linear, linear without noise, light, smooth): sky at the left, a nebula with structure at
    the right and in it a patch without any (``smooth``). Noise grows with the light (``photon``)."""
    rng = np.random.default_rng(5)
    k = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None])
    k[0, 0] = 1
    tex = np.fft.irfft2(np.fft.rfft2(rng.normal(size=(n, n))) * k ** -1.5, s=(n, n))
    tex = np.clip(1 + 0.55 * tex / tex.std(), 0.05, None)
    yy, xx = np.mgrid[:n, :n] / n
    light = 3000 * np.exp(-(((xx - 0.66) / 0.18) ** 2 + ((yy - 0.5) / 0.26) ** 2)) * tex
    light = gaussian_filter(light, 1.4)
    smooth = (np.abs(yy - 0.5) < 0.13) & (np.abs(xx - 0.62) < 0.07)
    light = np.where(smooth, gaussian_filter(light, 25), light)
    grain = gaussian_filter(rng.normal(size=(n, n)), 0.55)
    grain *= NOISE / grain.std()
    if photon:
        grain = grain * np.sqrt(1 + light / 120)
    clean = SKY + light
    inner = (np.abs(yy - 0.5) < 0.09) & (np.abs(xx - 0.62) < 0.04)
    return (clean + grain).astype(np.float32), clean.astype(np.float32), light, inner


def _band(a, name):
    """The part of ``a`` that the detail slider ``name`` acts on."""
    lo, hi = {'fine': (0, 1.5), 'medium': (1.5, 4.0), 'large': (4.0, 11.0)}[name]
    return (gaussian_filter(a, lo) if lo else a) - gaussian_filter(a, hi)


class TestClean:
    @pytest.mark.parametrize('state', [None, {}, [], 'x', {'fine': 0}, {'fine': None}, {'fine': 'much'},
                                       {'fine': float('nan')}, {'protect': False}, {'curves': {}},
                                       {'curves': {'lum': [[0, 0], [1, 1]]}}, {'curves': 'straight'},
                                       {'curves': {'lum': [[0, 0], [0.5, 0.5], [1, 1]]}},
                                       {'curves': {'lum': [[0.2, 0.4]]}}, {'glow': 40}])
    def test_what_changes_nothing_is_none(self, state):
        assert fin.clean(state) is None

    def test_values_are_held_inside_their_range_and_unknown_ones_dropped(self):
        assert fin.clean({'fine': 400, 'hue_red': -400, 'medium': '30', 'glow': 3}) == \
            {'fine': 100.0, 'hue_red': -100.0, 'medium': 30.0}

    def test_protect_is_kept_only_beside_something_it_acts_on(self):
        assert fin.clean({'fine': 10, 'protect': False}) == {'fine': 10.0, 'protect': False}
        assert fin.clean({'fine': 10, 'protect': True}) == {'fine': 10.0}
        curve = {'lum': [[0, 0], [0.5, 0.6], [1, 1]]}
        assert 'protect' not in fin.clean({'curves': curve, 'protect': False})

    def test_curve_points_are_sorted_apart_and_limited(self):
        got = fin.clean({'curves': {'red': [[1, 2], [0.5, 0.7], [0.5001, 0.1], [-1, 0]], 'odd': [[0, 1], [1, 0]]}})
        assert got == {'curves': {'red': [[0.0, 0.0], [0.5, 0.1], [1.0, 1.0]]}} or \
            got == {'curves': {'red': [[0.0, 0.0], [0.5, 0.7], [1.0, 1.0]]}}
        many = [[i / 40, (i / 40) ** 2] for i in range(41)]
        assert len(fin.clean({'curves': {'lum': many}})['curves']['lum']) == fin.MAX_POINTS

    def test_a_clean_state_stays_as_it_is_and_the_input_is_not_changed(self):
        state = {'fine': 12.34, 'curves': {'lum': [[0, 0], [0.4, 0.55], [1, 1]]}}
        once = fin.clean(state)
        assert fin.clean(once) == once and state['fine'] == 12.34


class TestCurves:
    POINTS = [[0.0, 0.05], [0.2, 0.1], [0.45, 0.6], [0.7, 0.6], [1.0, 0.9]]

    def test_goes_through_its_points_and_matches_scipys_monotone_cubic(self):
        pts = np.array(self.POINTS)
        x = np.linspace(0, 1, 301)
        assert np.allclose(fin.curve_values(self.POINTS, pts[:, 0]), pts[:, 1])
        assert np.allclose(fin.curve_values(self.POINTS, x), PchipInterpolator(pts[:, 0], pts[:, 1])(x))

    def test_stays_between_neighbouring_points_and_level_outside(self):
        steep = [[0.1, 0.2], [0.5, 0.25], [0.52, 0.95], [0.9, 1.0]]
        y = fin.curve_values(steep, np.linspace(0, 1, 2001))
        assert np.all(np.diff(y) >= -1e-12) and y[0] == pytest.approx(0.2) and y[-1] == pytest.approx(1.0)

    def test_the_table_follows_the_curve_and_keeps_a_ramp_smooth(self):
        ramp = np.linspace(0, 1, 60_001, dtype=np.float32)[None]
        got = fin._through_curve(ramp, self.POINTS)
        assert np.abs(got - fin.curve_values(self.POINTS, ramp)).max() < 1e-4
        rising = got[0][ramp[0] < 0.44]
        assert (np.diff(rising) > 0).mean() > 0.98           # a rounded table index would give steps


class TestNothingToDo:
    def test_the_same_array_comes_back(self):
        img = np.full((40, 50, 3), 0.3, np.float32)
        for state in (None, {}, {'fine': 0, 'protect': False}):
            assert fin.apply_finish(img, state) is img

    def test_rendering_without_finishing_is_what_it_was(self):
        linear = _rgb(_scene()[0][:200, 200:460])
        plain = render_preview_rgb_float(linear, stretch='ghs')
        assert np.array_equal(plain, render_preview_rgb_float(linear, stretch='ghs', finish=None))
        assert np.array_equal(plain, render_preview_rgb_float(linear, stretch='ghs', finish={'fine': 0}))

    def test_a_tiny_or_empty_looking_picture_is_no_problem(self):
        state = {'fine': 50, 'large': 50, 'saturation': 50, 'curves': {'lum': [[0, 0], [0.5, 0.6], [1, 1]]}}
        for shape in ((7, 9, 3), (30, 200, 3), (64, 64, 3)):
            out = fin.apply_finish(np.zeros(shape, np.float32), state, np.zeros(shape, np.float32))
            assert out.shape == shape and np.isfinite(out).all() and out.max() == 0.0


class TestDetail:
    @staticmethod
    def _star(state):
        """Brightness round a star on an even background, less the background."""
        yy, xx = np.mgrid[:300, :300]
        r = np.hypot(yy - 150, xx - 150)
        plane = 0.25 + 0.6 * np.exp(-r ** 2 / (2 * 1.6 ** 2))
        plane = plane + np.random.default_rng(1).normal(0, 0.002, plane.shape)
        out = luminance(fin.apply_finish(_rgb(plane), state)) - 0.25
        return float(out[r < 1].mean()), min(float(np.median(out[(r >= a) & (r < a + 2)])) for a in range(4, 22, 2))

    def test_no_dark_ring_round_a_star(self):
        state = {'fine': 80, 'medium': 60, 'large': 40}
        before, _ring = self._star(None)
        peak, ring = self._star(state)
        assert ring > -0.01 and peak == pytest.approx(before, abs=0.04)
        assert self._star({**state, 'protect': False})[1] < -0.04       # what it is protected from

    def test_a_filament_is_lifted_though_a_star_is_not(self):
        yy, xx = np.mgrid[:300, :300]
        plane = 0.3 + 0.08 * np.exp(-((yy - 0.4 * xx - 90) / 3.0) ** 2)
        plane = plane + np.random.default_rng(1).normal(0, 0.002, plane.shape)
        out = luminance(fin.apply_finish(_rgb(plane), {'medium': 60}))
        on = np.abs(yy - 0.4 * xx - 90) < 1
        off = np.abs(yy - 0.4 * xx - 90) > 25
        inner = (slice(40, 260), slice(40, 260))
        before = plane[inner][on[inner]].mean() - plane[inner][off[inner]].mean()
        after = out[inner][on[inner]].mean() - out[inner][off[inner]].mean()
        assert after > 1.4 * before

    @pytest.mark.parametrize('name', ['fine', 'medium'])
    def test_lifts_the_picture_and_not_its_noise(self, name):
        """In the sky, and in a smooth bright place, whose photon noise is several times the sky's."""
        linear, clean, light, smooth = _scene()
        shown = _shown(linear)
        out = luminance(fin.apply_finish(_rgb(shown), {name: 60}, _rgb(linear)))
        truth, before, after = (_band(a, name) for a in (_shown(clean), shown, out))
        for place in (light < 5, smooth):
            assert after[place].std() < 1.05 * before[place].std()
        rich = (light > 400) & ~smooth
        assert (after * truth)[rich].sum() > 1.1 * (before * truth)[rich].sum()
        bare = _band(luminance(fin.apply_finish(_rgb(shown), {name: 60, 'protect': False}, _rgb(linear))), name)
        assert bare[smooth].std() > 1.8 * before[smooth].std()

    def test_a_denoised_sky_does_not_open_the_noisy_bright_parts(self):
        linear, clean, light, smooth = _scene()
        w = np.clip(light / 400, 0, 1)
        mixed = (clean + (linear - clean) * w + 0.35 * gaussian_filter(linear - clean, 1.0) * (1 - w)).astype(np.float32)
        shown = _shown(mixed)
        out = luminance(fin.apply_finish(_rgb(shown), {'fine': 80}, _rgb(mixed)))
        assert _band(out, 'fine')[smooth].std() < 1.05 * _band(shown, 'fine')[smooth].std()

    def test_left_of_the_middle_smooths(self):
        linear, _clean, light, _smooth = _scene()
        shown = _shown(linear)
        out = luminance(fin.apply_finish(_rgb(shown), {'fine': -100}, _rgb(linear)))
        rich = light > 400
        assert _band(out, 'fine')[rich].std() < 0.6 * _band(shown, 'fine')[rich].std()
        assert out.mean() == pytest.approx(shown.mean(), abs=2e-3)


class TestNoiseMap:
    def test_finds_how_much_the_noise_grows_with_the_light(self):
        linear, _clean, light, smooth = _scene()
        noise = fin._Noise(linear)
        n = linear.shape[0]
        rise = noise.rise_at(np.arange(n), np.arange(n))
        true = np.sqrt(1 + light / 120)
        assert rise.shape == linear.shape
        assert np.median(rise[light < 2]) == pytest.approx(1.0, abs=0.15)
        assert np.median(rise[smooth] / true[smooth]) == pytest.approx(1.0, abs=0.2)

    def test_stars_do_not_count_as_noise(self):
        rng = np.random.default_rng(2)
        plane = rng.normal(400, 10, (480, 480)).astype(np.float32)
        alone = fin._Noise(plane)
        yy, xx = np.mgrid[-6:7, -6:7]
        blob = 5000 * np.exp(-(yy ** 2 + xx ** 2) / (2 * 1.3 ** 2))
        for y, x in rng.integers(10, 470, (250, 2)):
            plane[y - 6:y + 7, x - 6:x + 7] += blob
        crowded = fin._Noise(plane)
        assert np.median(crowded.rise) < 1.2 * np.median(alone.rise)
        assert crowded.sky[0] == pytest.approx(alone.sky[0], rel=0.15)

    def test_a_picture_without_noise_or_too_small_has_no_map(self):
        for plane in (np.zeros((200, 200), np.float32), np.random.default_rng(0).random((15, 15), np.float32)):
            noise = fin._Noise(plane)
            assert noise.rise is None and not noise.rise_at(np.arange(4), np.arange(5)).any()


class TestColour:
    @staticmethod
    def _patches(noise=0.0):
        """Six squares in the six hues on grey, faint enough to have room for more colour."""
        img = np.full((120, 180, 3), 0.4, np.float32)
        hues = np.array([[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 1]], np.float32)
        for i, h in enumerate(hues):
            img[60:, i * 30:i * 30 + 30] += 0.08 * (h - h.mean())
        img = img + np.random.default_rng(3).normal(0, noise, img.shape) if noise else img
        return img.astype(np.float32)

    @staticmethod
    def _amount(img):
        """Colour in each of the six squares."""
        return np.array([np.ptp(img[70:110, i * 30 + 8:i * 30 + 22].mean(axis=(0, 1))) for i in range(6)])

    def test_more_or_no_colour_at_the_same_brightness_and_hue(self):
        img = self._patches()
        more, none = (fin.apply_finish(img, {'saturation': v, 'protect': False}) for v in (50, -100))
        assert np.allclose(luminance(more), luminance(img), atol=1e-5)
        assert np.allclose(self._amount(more), 1.75 * self._amount(img), rtol=1e-3)
        assert np.allclose(self._amount(none), 0.0, atol=1e-6)
        a, b = (x[70:110] - luminance(x)[70:110, :, None] for x in (img, more))
        assert np.allclose(b, 1.75 * a, atol=1e-5)

    @pytest.mark.parametrize('i', range(6))
    def test_a_single_colour_changes_that_colour_only(self, i):
        img = self._patches()
        out = fin.apply_finish(img, {f'hue_{fin.BANDS[i]}': 50, 'protect': False})
        factor = self._amount(out) / self._amount(img)
        assert factor[i] == pytest.approx(1.75, rel=0.02)
        assert np.allclose(np.delete(factor, i), 1.0, atol=0.02)

    def test_the_grey_sky_keeps_its_colour_noise(self):
        img = self._patches(noise=0.01)
        spread = lambda a: float(np.ptp(gaussian_filter(a[:50], (1.5, 1.5, 0)), axis=-1).std())      # noqa: E731
        kept, bare = (fin.apply_finish(img, {'saturation': 60, 'protect': p}) for p in (True, False))
        assert spread(kept) < 1.15 * spread(img) and spread(bare) > 1.7 * spread(img)
        assert (self._amount(kept) > 1.6 * self._amount(img)).all()

    def test_strong_colour_stops_at_the_edge_without_changing_hue(self):
        img = np.zeros((40, 40, 3), np.float32) + np.array([0.9, 0.5, 0.3], np.float32)
        out = fin.apply_finish(img, {'saturation': 100, 'protect': False})
        assert out.max() <= 1.0 and out.min() >= 0.0
        a, b = (x[0, 0] - luminance(x)[0, 0] for x in (img, out))
        assert np.allclose(a / np.abs(a).max(), b / np.abs(b).max(), atol=1e-3) and b[0] > a[0]


class TestChain:
    CURVE = [[0.0, 0.0], [0.5, 0.65], [1.0, 1.0]]

    def test_a_brightness_curve_keeps_the_colour(self):
        img = TestColour._patches()
        out = fin.apply_finish(img, {'curves': {'lum': self.CURVE}})
        assert np.allclose(luminance(out), fin.curve_values(self.CURVE, luminance(img)), atol=2e-3)
        a, b = img[90, 15], out[90, 15]
        assert np.argsort(a).tolist() == np.argsort(b).tolist() and b[0] > b[1]

    def test_a_colour_curve_changes_only_its_channel(self):
        img = TestColour._patches()
        out = fin.apply_finish(img, {'curves': {'green': self.CURVE}})
        assert np.array_equal(out[..., 0], img[..., 0]) and np.array_equal(out[..., 2], img[..., 2])
        assert np.allclose(out[..., 1], fin.curve_values(self.CURVE, img[..., 1]), atol=1e-4)

    def test_histogram_shows_what_the_curves_act_on(self):
        img = np.full((64, 64, 3), 0.25, np.float32)
        img[:32] = 0.75
        for state in (None, {'curves': {'lum': self.CURVE}}):       # the curve itself does not move it
            info = {}
            fin.apply_finish(img, state, info=info)
            hist = info['curve_hist']
            assert hist.shape == (4, fin.HIST_BINS) and hist.max() == 1.0
            assert np.flatnonzero(hist[0]).tolist() == [fin.HIST_BINS // 4, 3 * fin.HIST_BINS // 4]


class TestReuse:
    """The live preview's short cuts give what the plain call gives."""

    ALL = {'fine': 50, 'medium': 45, 'large': 30, 'saturation': 30, 'hue_red': 25,
           'curves': {'lum': [[0, 0], [0.22, 0.18], [0.6, 0.66], [1, 1]], 'blue': [[0, 0], [0.5, 0.54], [1, 1]]}}

    @staticmethod
    def _pair():
        linear = _rgb(_scene()[0]) + np.array([60, 0, -40], np.float32) * (_scene()[2] / 1000)[..., None]
        linear = linear.astype(np.float32)
        return linear, np.stack([_shown(linear[..., c]) for c in range(3)], axis=-1)

    def test_a_kept_memo_changes_nothing(self):
        linear, shown = self._pair()
        memo = {}
        for state in (self.ALL, {**self.ALL, 'medium': 80}, {'fine': 30, 'protect': False}, {'curves': self.ALL['curves']},
                      self.ALL):
            assert np.array_equal(fin.apply_finish(shown, state, linear, memo=memo),
                                  fin.apply_finish(shown, state, linear))

    @pytest.mark.parametrize('box', [(250, 200, 450, 340), (0, 0, 180, 150), (480, 470, 600, 600)])
    def test_a_part_is_the_same_as_in_the_whole_picture(self, box):
        linear, shown = self._pair()
        whole = fin.Whole(shown, fin.FullPicture(linear))
        x0, y0, x1, y1 = box
        memo = {}
        for state in (self.ALL, {**self.ALL, 'large': 0, 'saturation': 0}, {**self.ALL, 'protect': False}):
            full = fin.apply_finish(shown, state, linear)[y0:y1, x0:x1]
            part = fin.finish_part(shown, state, whole, box, memo)
            assert part.shape == full.shape
            assert np.percentile(np.abs(part - full), 99.9) < 1.5 / 255

    @pytest.mark.parametrize('name', ['medium', 'large'])
    def test_a_reduced_copy_shows_what_the_full_picture_will_get(self, name):
        linear, shown = self._pair()
        full = luminance(fin.apply_finish(shown, {name: 60}, linear)) - luminance(shown)
        small, small_shown = linear[::3, ::3].copy(), shown[::3, ::3].copy()
        copy = luminance(fin.apply_finish(small_shown, {name: 60}, small, 1 / 9, full=fin.FullPicture(linear),
                                          step=3)) - luminance(small_shown)
        sampled = full[::3, ::3]
        assert np.corrcoef(copy.ravel(), sampled.ravel())[0, 1] > 0.97
        assert copy.std() == pytest.approx(sampled.std(), rel=0.08)

    def test_a_stretch_that_is_no_curve_falls_back_to_the_copy_itself(self):
        linear, shown = self._pair()
        uneven = shown * np.linspace(0.5, 1.0, shown.shape[1], dtype=np.float32)[None, :, None]
        small, small_shown = linear[::3, ::3].copy(), uneven[::3, ::3].copy()
        assert np.array_equal(
            fin.apply_finish(small_shown, {'medium': 60}, small, 1 / 9, full=fin.FullPicture(linear), step=3).shape,
            small_shown.shape)
        layers = fin._Layers(luminance(small_shown), luminance(small), 3.0, True, fin.FullPicture(linear), 3)
        assert np.array_equal(np.minimum(layers.planes[0], luminance(small_shown)), layers.planes[0])
