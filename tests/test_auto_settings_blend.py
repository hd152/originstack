"""Regression tests for the target-type blend in src/auto_settings.py (_blend_weights /
_apply_dynamic_settings).

Since 2026-12 the weights come from the target's metadata alone (an even share per type, the
inferred type's raised by its confidence): measured on the sample sessions, a sub's pixel signals
cannot tell one type from another, and the old pixel blend came out flat. These tests check:
  1. the weights: sums, the prior's share, no prior = even shares;
  2. calibration: a confidently named target gets its own preset's on/off choices, and numbers
     pulled a quarter of the way toward the other presets (the 75/25 mix the presets were tuned
     under on real runs);
  3. real-data regressions (Trifid, sample-session signals) and the baseline / Phase 1 rules.
"""
from __future__ import annotations

import pytest

from src import auto_settings as a
from tests._helpers import auto_args as _args
from tests._helpers import named_target_weights, neutral_signals

TYPES = list(a.TARGET_LABELS)


class TestBlendWeights:
    def test_weights_sum_to_one(self):
        for t in TYPES:
            assert sum(named_target_weights(t).values()) == pytest.approx(1.0, abs=1e-9)
        assert sum(a._blend_weights().values()) == pytest.approx(1.0, abs=1e-9)

    @pytest.mark.parametrize('conf, share', [(1.0, 0.75), (0.85, 0.69), (0.4, 0.37)])
    def test_prior_share(self, conf, share):
        w = a._blend_weights(prior_type='galaxy', prior_confidence=conf)
        assert w['galaxy'] == pytest.approx(share, abs=0.01)
        assert max(w, key=w.get) == 'galaxy'

    def test_no_prior_is_even(self):
        w = a._blend_weights(neutral_signals())
        assert all(v == pytest.approx(1 / len(TYPES)) for v in w.values())

    def test_zero_confidence_prior_has_no_effect(self):
        assert a._blend_weights(prior_type='galaxy', prior_confidence=0.0) == a._blend_weights()

    def test_unknown_prior_type_has_no_effect(self):
        assert a._blend_weights(prior_type='comet', prior_confidence=1.0) == a._blend_weights()

    def test_pixel_signals_do_not_move_the_weights(self):
        # the sample sessions' signals (Sculptor's and M27's, measured 2026-12) give the same
        # weights as no signals at all
        sculptor = neutral_signals(median_filling=0.25, diffuse_excess=0.93, peak_excess=1.94,
                                   star_count=47.4, dynamic_range=4.72)
        m27 = neutral_signals(median_filling=0.07, diffuse_excess=0.76, peak_excess=1.91,
                              star_count=168.7, dynamic_range=5.38)
        assert a._blend_weights(sculptor) == a._blend_weights(m27) == a._blend_weights()

    def test_pixels_alone_classify_nothing(self):
        assert a._classify(neutral_signals(star_count=300)) == 'unknown'


def _vote(ttype, attr, baseline):
    listed = dict(a._TARGET_SETTINGS.get(ttype, []))
    return listed.get(attr, baseline)


class TestCalibrationForNamedTargets:
    """A target named with confidence 1 gets its preset's on/off choices, and each number a
    quarter of the way from its preset's value toward the other presets' average."""

    @pytest.mark.parametrize("ttype", TYPES)
    def test_named_target_gets_its_preset(self, ttype):
        args = _args()
        base = _args()
        w = named_target_weights(ttype)
        a._apply_dynamic_settings(neutral_signals(ttype), w, args)
        for attr, expected in a._TARGET_SETTINGS.get(ttype, []):
            got = getattr(args, attr, None)
            assert got is not None, f"{ttype}.{attr} was never set"
            if isinstance(expected, (bool, str)):
                assert got == expected, f"{ttype}.{attr}: got {got}, want {expected}"
                continue
            baseline = getattr(base, attr, None)
            others = [_vote(t, attr, baseline) for t in a._TARGET_SETTINGS if t != ttype]
            others = [float(v) for v in others if v is not None]
            pull = abs(sum(others) / len(others) - float(expected)) if others else 0.0
            assert abs(got - expected) <= 0.26 * pull + 0.51, (
                f"{ttype}.{attr}: got {got}, want ~{expected} (pull {pull:.3f})")

    def test_emission_nebula_local_contrast_is_conservative(self):
        args = _args()
        a._apply_dynamic_settings(neutral_signals('emission_nebula'),
                                  named_target_weights('emission_nebula'), args)
        assert 0.25 < args.local_contrast_strength < 0.6


class TestRealTrifidRegression:
    """Replays a real Trifid Nebula run's Auto Advisor signals (header OBJECT='Trifid Nebula',
    conf=0.90) and checks it still lands close to the values hand-validated on its render."""

    def _trifid_signals(self):
        return {
            'median_filling': 0.00, 'diffuse_excess': 0.69, 'peak_excess': 1.8,
            'concentration': 1.8 / 0.69, 'star_count': 277, 'dynamic_range': 5.0,
            'fwhm': 7.8, 'snr': 10.0, 'n_frames': 239, 'strehl': 0.0,
            'dispersion': 0.0, 'median_ellipticity': 0.0,
        }

    def _run(self):
        sig = self._trifid_signals()
        w = a._blend_weights(sig, prior_type='emission_nebula', prior_confidence=0.90)
        args = _args()
        a._apply_dynamic_settings(sig, w, args)
        return w, args

    def test_deconvolve_stays_off(self):
        assert self._run()[1].deconvolve is False

    def test_stretch_params_close_to_hand_validated_values(self):
        args = self._run()[1]
        # hand-validated: ghs_b=5.0, ghs_sp=0.10 (the emission_nebula preset's comment)
        assert 3.0 < args.ghs_b < 8.0
        assert 0.05 < args.ghs_sp < 0.20

    def test_emission_nebula_is_the_dominant_weight(self):
        w = self._run()[0]
        assert max(w, key=w.get) == 'emission_nebula'
        assert w['emission_nebula'] > 0.5


def _parser_args():
    """Real parser defaults, so every preset attr has a baseline -- the
    state _apply_dynamic_settings actually runs against."""
    from src.cli import build_parser
    ns = build_parser().parse_args(['-d', 'x', '-o', 'y'])
    ns._explicit_cli_dests = set()
    return ns


class TestUnlistedAttrsKeepBaseline:
    """A preset that does not list an attr votes for the baseline. Before
    this, a value only one preset listed was applied at full strength to
    every target (renormalized over the listing presets alone)."""

    def test_star_field_does_not_inherit_single_preset_settings(self):
        base = _parser_args()
        args = _parser_args()
        a._apply_dynamic_settings(neutral_signals('star_field'), named_target_weights('star_field'),
                                  args)
        for attr in ('denoise_aniso', 'masked_correlation', 'pre_gradient_removal'):
            assert getattr(args, attr) == getattr(base, attr), attr
        assert args.chroma_nr_large_sigma < 5.0          # galaxy-only 50: a 3.6% share of it
        assert args.ghs_hp == pytest.approx(base.ghs_hp, abs=0.005)  # planetary-only 0.92
        assert abs(args.aniso_iterations - base.aniso_iterations) <= 1

    def test_no_prior_gives_the_presets_majority_and_average(self):
        base = _parser_args()
        args = _parser_args()
        a._apply_dynamic_settings(neutral_signals(), a._blend_weights(), args)
        assert args.galaxy_mode is False and args.deconvolve is False
        vals = [float(_vote(t, 'ghs_b', base.ghs_b)) for t in a._TARGET_SETTINGS]
        assert args.ghs_b == pytest.approx(sum(vals) / len(vals), abs=1e-3)


class TestNoPhase1Settings:
    """--auto runs after Phase 1, so a Phase 1 setting in a preset never
    takes effect on the run itself; it only reaches the saved config, and a
    re-run from that config processes the frames differently.
    pre_gradient_removal sat in three presets that way."""

    def _phase1_attrs(self):
        from src import checkpoint
        return set(checkpoint._group_dests(checkpoint._P1_GROUPS)) | set(checkpoint._P1_EXTRA)

    def test_presets_list_no_phase1_attr(self):
        p1 = self._phase1_attrs()
        for ttype, settings in a._TARGET_SETTINGS.items():
            bad = [k for k, _ in settings if k in p1]
            assert not bad, f"{ttype}: {bad}"

    @pytest.mark.parametrize("ttype", TYPES)
    def test_blend_leaves_phase1_attrs_alone(self, ttype):
        base = _parser_args()
        args = _parser_args()
        a._apply_dynamic_settings(neutral_signals(ttype), named_target_weights(ttype), args)
        for attr in self._phase1_attrs() - {'auto', 'preset'}:
            assert getattr(args, attr, None) == getattr(base, attr, None), attr
