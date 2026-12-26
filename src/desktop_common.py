"""Desktop-app pieces that do not depend on a GUI toolkit.

Field labels, the "what did you image?" cards, run modes, frame-count text and the
Phase 4 step labels. Shared by the Qt window (``src/qt_app``) and the legacy tkinter one
(``src/desktop_app``), so both show the same wording and translation keys.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from src.i18n import N_, _

# Shown on the main form itself; every other setting lives behind "Additional options", in its
# group. Only what most runs must decide belongs here: a new setting goes in its group, or the
# form fills up again (it once held 17 of these and was taller than two windows).
_COMMON_DESTS = ['directory', 'live', 'output', 'temp_dir']

# Human field labels. Anything not listed falls back to the dest name with
# underscores spaced and the first letter capitalised ("stack_method" ->
# "Stack method"). Only the cases where that reads badly are overridden.
_FIELD_LABELS = {
    'directory': N_('Light frames'),
    'output': N_('Output'),
    'temp_dir': N_('Temp folder'),
    'live': N_('Live stacking'),
    'look': N_('Saved look'),
    'parallel': N_('Workers'),
    'use_gpu': N_('Use GPU'),
    'trail_reject': N_('Trail rejection'),
    'drizzle_scale': N_('Drizzle scale'),
    'plate_solve': N_('Plate solve'),
    'color_calibrate': N_('Colour calibrate'),
    'remove_stars': N_('Starless sidecar'),
    'deconvolve_mode': N_('Deconvolution'),
    'nn_deconv_blend': N_('Learned sharpening strength'),
    'nn_tilt_equalise': N_('Local optical correction'),
    'session_cfa_eq': N_('Session colour equalisation'),
    'ca_correction': N_('Chromatic aberration fix'),
    'cfa_drizzle': N_('Bayer drizzle'),
    'dark_temp_model': N_('Dark temperature model'),
    'super_res_iters': N_('Super-resolution passes'),
    'bg_method': N_('Background method'),
    'scnr': N_('SCNR (green removal)'),
    'origin_compare': N_("Compare with the Origin's own stack"),
    'animate': N_('Animation of what moved'),
    'imagemm': N_('Multi-frame restoration'),
    'imagemm_scale': N_('Restore at twice the resolution'),
    'checkup': N_('Image check-up'),
    'detail_check': N_('Real-detail check'),
    'field_check': N_('Field check: what changed?'),
    'transient_detect': N_('Compare with an earlier stack'),
    'photometry_target': N_('Target star'),
    'aavso_report': N_('AAVSO report'),
    'aavso_star': N_('AAVSO star name'),
    'aavso_obscode': N_('AAVSO observer code'),
    'gas_layers': N_('Gas layers'),
    'gas_strength': N_('Gas strength'),
    'gas_with': N_('Finished stacks for the gas layers'),
    'mpc_code': N_('MPC observatory code'),
    'mpc_observer': N_('MPC observer name'),
    'mpc_measurer': N_('MPC measurer name'),
}


# Groups and fields hidden until "Show expert options" is ticked: fine-tuning
# that --auto manages, diagnostics, and features the project's own testing
# found not to help on typical data. The CLI is unaffected.
_EXPERT_GROUP_PREFIXES = ('Advanced', 'Diagnostics')
_EXPERT_DESTS = {'cfa_drizzle', 'nmf_separate', 'starless_process', 'layered_stretch',
                 'bg_method', 'distortion_model'}


def _is_expert_group(title: str) -> bool:
    return title.startswith(_EXPERT_GROUP_PREFIXES)


def _is_expert_field(field: Dict[str, Any]) -> bool:
    return field['dest'] in _EXPERT_DESTS or 'experimental' in (field.get('help') or '').lower()


# Required paths: being set is not a change worth marking.
_NO_CHANGE_MARK = {'directory', 'output', 'temp_dir'}

# Where the desktop app's default differs from the command line's: the form starts with these
# values and always submits them (the command line keeps its own default; a value equal to the
# form's start would otherwise not be sent at all).
_DESKTOP_DEFAULTS = {'live': True}


def _field_label(field: Dict[str, Any]) -> str:
    """The English label, which is also its translation key."""
    dest = field['dest']
    return _FIELD_LABELS.get(dest, dest.replace('_', ' ').capitalize())


def _field_label_ui(field: Dict[str, Any]) -> str:
    return _(_field_label(field))

# ── Setup: "what did you image?" cards and the run mode ─────────────

_EXAMPLES_DIR = Path(__file__).resolve().parent / 'data' / 'examples'

# key, title, description, target_type value, comet_mode value, example file,
# example caption. A card is only a view over the target_type/comet_mode/planetary_align
# fields (the same Variables the Additional options widgets use), so a pick
# reaches the run through read_form() like any other change. Descriptions
# say only what auto_settings._TARGET_SETTINGS does for that type.
_TARGET_CARDS = (
    ('auto', N_('Auto-detect'),
     N_('Recognised from the session, header or folder name, then the frames.'),
     '', False, None, None),
    ('galaxy', N_('Galaxy'),
     N_('Keeps the faint halo out of background removal; trims star size.'),
     'galaxy', False, 'galaxy.jpg', N_('Example galaxy: Whirlpool Galaxy (M51), Celestron Origin')),
    ('nebula', N_('Nebula'),
     N_('Diffuse emission: a gentler stretch, stars kept full size.'),
     'emission_nebula', False, 'nebula.jpg', N_('Example nebula: Omega Nebula (M17), Celestron Origin')),
    ('cluster', N_('Star cluster'),
     N_('Dense clusters: a dark sky background, stars kept full size.'),
     'globular_cluster', False, None, None),
    ('starfield', N_('Star field'),
     N_('Rich star fields and Milky Way regions; light local contrast.'),
     'star_field', False, 'starfield.jpg',
     N_('Example star field: Sagittarius Star Cloud (M24), Celestron Origin')),
    ('comet', N_('Comet'),
     N_('Also stacks on the moving nucleus (saved as a second _comet image).'),
     '', True, 'comet.jpg', N_('Example comet: C/2025 A6 (Lemmon), Celestron Origin')),
    # a view over planetary_align, not target_type (FormModel.pick_target)
    ('planet', N_('Moon, Sun, planets'),
     N_('For video: the sharpest frames are aligned and stacked.'),
     '', False, None, None),
)
# target_inference's source codes, as the phrase shown after a target name.
_SOURCE_PHRASES = {'session': N_('from the session file'), 'header': N_('from the FITS header'),
                   'folder': N_('from the folder name'), 'filename': N_('from the file name'),
                   'simbad': N_('from SIMBAD')}


def _from_source(src: Optional[str]) -> str:
    return _(_SOURCE_PHRASES[src]) if src in _SOURCE_PHRASES else ''


def _target_label(target_type: str) -> str:
    from src.auto_settings import TARGET_LABELS
    return _(TARGET_LABELS.get(target_type, target_type))


# Inferred target types -> the card that shows them.
_TYPE_TO_CARD = {'galaxy': 'galaxy', 'emission_nebula': 'nebula', 'reflection_nebula': 'nebula',
                 'planetary_nebula': 'nebula', 'globular_cluster': 'cluster',
                 'star_field': 'starfield', 'wide_field': 'starfield'}

# key, title, description, preset value. Only two: the default settings are
# the measured best, and --preset quality forces per-frame L.A.Cosmic (~2.5
# min for <0.3% change) and deconvolution (no help at typical Origin SNR), so
# offering it as "best quality" would sell a slower run, not a better one.
_RUN_MODES = (
    ('full', N_('Full quality'), N_('Recommended. Every step that measured as an improvement.'), ''),
    ('quick', N_('Quick look'), N_('Faster check: no outlier rejection, lighter processing.'), 'quick'),
)

# ── Stacking and Science ─────────────────────────────────────────────

# The two front ends of the form. Both make the same linear stack; Stacking finishes it into a
# picture, Science measures it. (key, title, description)
APP_MODES = (
    ('stack', N_('Stacking'), N_('Make a finished picture from your frames.')),
    ('science', N_('Science'), N_('Measure stars, movers and changes in your frames.')),
)
SCIENCE_GROUP = 'Science'        # the argparse group: used in Science mode only

# key, title, description, the settings a ticked card submits, the fields it brings up. Several
# cards can be ticked at once: one run answers them all.
_SCIENCE_CARDS = (
    ('brightness', N_('Star brightnesses'),
     N_('Every star on the stack, calibrated against Gaia (table).'),
     {'photometry': True}, ()),
    ('lightcurve', N_('Variable star'),
     N_('Every star on every frame: light curves and a search for periods and dips.'),
     {'photometry_timeseries': True, 'lightcurve_analysis': True},
     ('photometry_target', 'aavso_report', 'aavso_star', 'aavso_obscode')),
    ('movers', N_('Asteroids'),
     N_('Finds what moves against the stars, and lists its track.'),
     {'moving_objects': True}, ()),
    ('changes', N_('What changed?'),
     N_('Checks the field against catalogues for new or changed sources (needs internet).'),
     {'field_check': True}, ('mpc_observer', 'mpc_code')),
    ('double', N_('Double star'),
     N_('Separation, angle and brightness difference, measured on every frame.'),
     {'double_star': 'auto'}, ('double_star',)),
    ('comet', N_('Comet'),
     N_('Brightness, colour, dust and position through the session (needs internet).'),
     {'comet_measure': True}, ()),
)
# What ticking cards sets; not counted as "changed" settings.
_SCIENCE_CARD_DESTS = {d for c in _SCIENCE_CARDS for d in c[3]}
# Fields under the cards, in this order; transient_detect is always there, the others come
# with their card.
_SCIENCE_FIELDS = ['photometry_target', 'aavso_report', 'aavso_star', 'aavso_obscode',
                   'mpc_observer', 'mpc_code', 'double_star', 'transient_detect']

# Not used in Science mode: the picture questions its form does not ask, and a stacked image
# opened for post-processing alone.
_STACKING_ONLY_DESTS = {'target_type', 'comet_mode', 'preset', 'from_stack', 'gas_layers', 'gas_with',
                        'planetary_align'}
# Read only for the finished picture: used in Science mode when that is asked for too.
_PICTURE_DESTS = {'denoiser', 'deconvolve_mode', 'imagemm', 'imagemm_scale', 'detail_check', 'checkup',
                  'uncertainty_propagate', 'hdr_combine', 'remove_stars', 'nn_uncertainty'}

# Fields the cards and run mode set; not counted as "changed" settings.
_PICKER_DESTS = {'target_type', 'comet_mode', 'preset', 'planetary_align'}


# discover_frames() kinds, singular and plural.
_FRAME_KINDS = {'light': (N_('{n} light'), N_('{n} lights')),
                'dark': (N_('{n} dark'), N_('{n} darks')),
                'flat': (N_('{n} flat'), N_('{n} flats')),
                'bias': (N_('{n} bias'), N_('{n} bias frames')),
                'darkflat': (N_('{n} dark flat'), N_('{n} dark flats')),
                'video': (N_('{n} video'), N_('{n} videos'))}


def with_export_checkboxes(form: Dict[str, Any], typed: str, ticked: Dict[str, bool]) -> Dict[str, Any]:
    """``form`` with ``export`` = the formats typed under Additional options plus the ticked
    "Also save" boxes (png, png16), each once, in that order. Unchanged when nothing is
    ticked, so an untouched form still leaves --export to its default."""
    extra = [f for f, on in ticked.items() if on]
    if not extra:
        return form
    fmts = [e.strip() for e in str(form.get('export', typed) or '').split(',') if e.strip()]
    fmts += [f for f in extra if f not in fmts]
    return {**form, 'export': ','.join(fmts)}


def _frame_count(kind: str, n: int) -> str:
    one, many = _FRAME_KINDS.get(kind, ('{n} ' + kind, '{n} ' + kind))
    return _(one if n == 1 else many, n=n)


# Labels of the Phase 4 steps the Post-processing panel can switch (postprocess.PHASE4_TOGGLES),
# marked here so the catalogs pick them up; the panel translates them where it shows them.
_PP_STEP_LABELS = {
    'gas': N_('Gas layers'),
    'hot_pixel': N_('Hot pixels'),
    'background': N_('Background extraction'),
    'chroma_nr': N_('Chroma noise reduction'),
    'sky_residual': N_('Sky residual correction'),
    'bilateral': N_('Bilateral denoise'),
    'acdnr': N_('ACDNR denoise'),
    'wavelet': N_('Wavelet denoise'),
    'nn': N_('Neural-network denoise / deconvolution'),
    'aniso': N_('Anisotropic diffusion'),
    'scnr': N_('SCNR'),
    'photo_cal': N_('Gray-locus colour calibration'),
    'deconvolve': N_('Deconvolution'),
    'star_reduce': N_('Star reduction'),
    'local_contrast': N_('Local contrast'),
    'sky_neutralize': N_('Final sky flatten'),
    'edge_bands': N_('Edge bands'),
}
