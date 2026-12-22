"""--from-stack: Phase 4 alone on an earlier run's linear main FITS."""
import os

import numpy as np
import pytest
from astropy.io import fits

from src import cli
from src.pipeline import postprocess_from_stack


def _linear_stack(path, h=160, w=200, rawstack=True, seed=0, creator=None):
    rng = np.random.default_rng(seed)
    img = 500.0 + rng.normal(0, 5.0, (3, h, w))
    yy, xx = np.mgrid[:h, :w]
    for y, x in ((40, 50), (100, 150), (120, 30)):
        img += 3000.0 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 4.0)
    hdu = fits.PrimaryHDU(img.astype(np.float32))
    hdu.header['RAWSTACK'] = rawstack
    hdu.header['NFRAMES'] = 12
    if creator:
        hdu.header['CREATOR'] = creator
    hdu.writeto(path)
    return img


def _args(argv):
    args = cli.parse_args(argv)
    cli.apply_post_parse_setup(args)
    return args


def test_directory_optional_only_with_from_stack():
    with pytest.raises(SystemExit):
        cli.parse_args([])
    assert cli.parse_args(['--from-stack', 'a.fits']).directory is None


def test_runs_phase4_writes_preview_and_leaves_input_alone(tmp_path):
    src = str(tmp_path / 'm51.fits')
    _linear_stack(src)
    before = open(src, 'rb').read()
    args = _args(['--from-stack', src, '--stretch', 'arcsinh'])
    assert args.output == str(tmp_path / 'm51_reprocessed.fits')
    out = postprocess_from_stack(src, args.output, args)
    assert out.shape == (160, 200, 3)
    assert os.path.exists(str(tmp_path / 'm51_reprocessed.jpg'))
    assert open(src, 'rb').read() == before


def test_uses_the_earlier_runs_config_with_cli_overrides(tmp_path):
    src = str(tmp_path / 'm51.fits')
    _linear_stack(src)
    with open(str(tmp_path / 'm51_config.toml'), 'w') as fh:
        fh.write('stretch = "arcsinh"\nlocal_contrast = false\npreview_black_sigma = 2.5\n')
    args = _args(['--from-stack', src, '--stretch', 'ghs'])
    assert args.config.endswith('m51_config.toml')
    assert args.local_contrast is False and args.preview_black_sigma == 2.5
    assert args.stretch == 'ghs'                      # explicit flag wins


def test_explicit_export_wins_over_the_earlier_runs_config(tmp_path):
    """The saved config records the earlier run's derived export switches; an --export on
    this run must win over them (output_xisf = false used to drop --export xisf)."""
    src = str(tmp_path / 'm51.fits')
    _linear_stack(src)
    with open(str(tmp_path / 'm51_config.toml'), 'w') as fh:
        fh.write('output_tiff = true\noutput_xisf = false\noutput_png = false\n'
                 'output_png16 = false\nlocal_contrast = false\n')
    args = _args(['--from-stack', src, '--export', 'xisf,png'])
    assert args.config.endswith('m51_config.toml')
    assert args.local_contrast is False                 # the rest of the config still loads
    assert args.output_xisf is True and args.output_png is True
    assert args.output_tiff is False and args.output_png16 is False


def test_saved_export_switches_apply_without_export(tmp_path):
    src = str(tmp_path / 'm51.fits')
    _linear_stack(src)
    with open(str(tmp_path / 'm51_config.toml'), 'w') as fh:
        fh.write('output_tiff = true\noutput_xisf = false\n')
    args = _args(['--from-stack', src])
    assert args.output_tiff is True and args.output_xisf is False


def test_config_key_value_overrides_keep_the_earlier_runs_config(tmp_path, capsys):
    """--config KEY=VALUE (as the CHANGELOG documents) sets that one setting on top of the
    earlier run's config; it used to be taken as a missing file's name, which set nothing
    and also kept <stem>_config.toml from loading."""
    src = str(tmp_path / 'm51.fits')
    _linear_stack(src)
    with open(str(tmp_path / 'm51_config.toml'), 'w') as fh:
        fh.write('local_contrast = false\npreview_black_sigma = 2.5\nnn_deconv_blend = 0.35\n')
    args = _args(['--from-stack', src, '--config', 'nn_deconv_blend=0.6',
                  '--config', 'preview_black_sigma=1', '--config', 'no_such_setting=3'])
    assert args.config.endswith('m51_config.toml')
    assert args.local_contrast is False                 # the saved config still loads
    assert args.nn_deconv_blend == 0.6 and args.preview_black_sigma == 1
    assert {'nn_deconv_blend', 'preview_black_sigma'} <= args._explicit_cli_dests
    assert 'no such setting' in capsys.readouterr().out


def test_split_config_args(tmp_path):
    f = tmp_path / 'a=b.toml'
    f.write_text('x = 1\n')
    path, ov = cli.split_config_args(['run.toml', 'stretch=ghs', 'flag=true', 'xs=[1, 2]', str(f)])
    assert path == str(f)                               # an existing file, even with "="
    assert ov == {'stretch': 'ghs', 'flag': True, 'xs': [1, 2]}
    assert cli.split_config_args(None) == (None, {})
    assert cli.split_config_args('run.toml') == ('run.toml', {})


def test_refuses_a_post_processed_or_same_path_output(tmp_path):
    # OriginStack's own file that is not its linear stack: refused (it would go through
    # Phase 4 twice). Another program's stack without RAWSTACK is welcome (test_stack_input).
    src = str(tmp_path / 'done.fits')
    _linear_stack(src, rawstack=False, creator='originstack.py')
    args = _args(['--from-stack', src])
    with pytest.raises(ValueError, match='RAWSTACK'):
        postprocess_from_stack(src, args.output, args)
    src2 = str(tmp_path / 'ok.fits')
    _linear_stack(src2)
    with pytest.raises(ValueError, match='-o must differ'):
        postprocess_from_stack(src2, src2, args)


def test_early_phase4_cache_hit_matches_and_settings_invalidate(tmp_path, capsys):
    src = str(tmp_path / 'm33.fits')
    _linear_stack(src, seed=3)
    outs = []
    for extra in ([], ['--stretch', 'ghs'], ['--bg-method', 'mesh']):
        args = _args(['--from-stack', src] + extra)
        capsys.readouterr()
        outs.append(postprocess_from_stack(src, args.output, args))
        outs[-1] = (outs[-1], 'reused from' in capsys.readouterr().out)
    (first, hit0), (second, hit1), (_third, hit2) = outs
    assert not hit0 and hit1 and not hit2          # stretch is late; bg method is early
    assert os.path.exists(str(tmp_path / 'm33_phase4cache.npz'))
    # a cache hit reproduces the early steps exactly (only the late ones differ here)
    args = _args(['--from-stack', src])
    again = postprocess_from_stack(src, args.output, args)
    np.testing.assert_array_equal(again, first)


def test_normal_runs_never_touch_the_cache(tmp_path):
    from src import postprocess as pp
    args = cli.parse_args(['-d', str(tmp_path)])
    assert not pp._early_cache_usable(args, None)
