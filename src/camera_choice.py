"""The camera a desktop user says they shoot with (the first-run question), toolkit-free.

Only the desktop app reads it, to choose the tips and options the Setup form shows. It never
becomes a pipeline setting: a run identifies the camera from the frame headers
(``camera_profile.identify``), whatever was picked here.
"""
from __future__ import annotations

from typing import NamedTuple, Optional, Tuple

from src.i18n import N_

SETTING_KEY = 'camera'
SITE = 'https://originstack.site/'


class Camera(NamedTuple):
    key: str
    label: str        # English; translated where shown
    examples: str     # a dim line under the label ('' for none)
    tip: str          # shown under the folder field while no folder is chosen
    page: str         # the website page for this camera, relative to SITE


CAMERAS: Tuple[Camera, ...] = (
    Camera('origin', N_('Celestron Origin'), '',
           N_('Choose a session folder copied from the Origin, for example '
              'Black_Eye_Galaxy_2026-03-14_21-20-36, with its files as they are: the target, '
              'the sky position and the calibration frames are read from it.'),
           'stack-celestron-origin.html'),
    Camera('seestar', N_('ZWO Seestar'), N_('S50, S30 and their Pro models'),
           N_('Turn on Save Each Frame in the Seestar app, then choose the target\'s _sub folder '
              '(for example M 31_sub), not the folder above it.'),
           'other-cameras.html#seestar'),
    Camera('dwarf', N_('DWARF'), N_('DWARF mini, DWARF 3'),
           N_('Choose the session\'s DWARF_RAW_TELE folder. The scope\'s own darks, flats and '
              'bias can be used too: see the guide.'),
           'other-cameras.html#dwarf'),
    Camera('dslr', N_('DSLR or mirrorless camera'), N_('Canon, Nikon, Sony and others'),
           N_('Put the RAW light frames in one folder, with any darks, flats and bias, and choose '
              'it. The automatic settings were tuned on short exposures: for long exposures at a '
              'wide field, say what you imaged rather than leaving it on Auto-detect.'),
           'other-cameras.html#folder'),
    Camera('astro', N_('Astronomy camera'), N_('ZWO, QHY, Player One and others'),
           N_('Choose the folder of FITS light frames, with any calibration frames. Frames from a '
              'mono camera are stacked once per filter, and L, R, G, B or Ha, OIII, SII stacks are '
              'combined into a colour picture.'),
           'other-cameras.html#limits'),
    Camera('other', N_('Something else'), '',
           N_('Choose the folder of light frames. FITS, camera RAW, TIFF, XISF and SER files are '
              'read.'),
           'other-cameras.html'),
)
BY_KEY = {c.key: c for c in CAMERAS}

# Setup options that only do something on an Origin session, hidden for other cameras
# (still shown when changed from the default, and while searching)
ORIGIN_ONLY_DESTS = frozenset({'origin_compare'})


def asked() -> bool:
    """True once the user answered or skipped the question."""
    from src.desktop_control import load_app_setting
    return load_app_setting(SETTING_KEY) is not None


def chosen() -> Optional[Camera]:
    """The camera picked, or None (not asked yet, skipped, or an unknown value)."""
    from src.desktop_control import load_app_setting
    return BY_KEY.get(str(load_app_setting(SETTING_KEY, '') or ''))


def choose(key: str) -> None:
    """Remember the answer; '' records a skip (so the question is not asked again)."""
    from src.desktop_control import save_app_setting
    save_app_setting(SETTING_KEY, key if key in BY_KEY else '')


def shows_origin_options(camera: Optional[Camera]) -> bool:
    """Origin-only options stay visible unless another camera was picked."""
    return camera is None or camera.key == 'origin'


def page_url(camera: Optional[Camera]) -> str:
    return SITE + (camera.page if camera is not None else 'other-cameras.html')
