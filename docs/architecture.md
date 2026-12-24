# OriginStack Architecture Diagram

This project is organized as a streaming astrophotography processing pipeline: raw frames are discovered, calibrated, aligned, stacked, and post-processed; the frames are held in memory only when they fit, and in temporary files otherwise. The diagram names the main modules; the full list is in [PROJECT_SPEC.md](../PROJECT_SPEC.md#module-inventory).

```mermaid
flowchart TB
    U[User / CLI / Desktop app]

    subgraph Entry[Entry and orchestration]
        CLI[originstack.py / cli.py]
        APP[qt_app/ + desktop_control.py + run_process.py]
        PIPE[pipeline.py + checkpoint.py]
        AUTO[auto_settings.py + target_inference.py]
        CFG[Config + models.py]
    end

    subgraph Inputs[Inputs and frame discovery]
        FR[frame_discovery.py + filter_sets.py]
        INFO[session_info.py]
        IO[io_fits.py + fits_file.py\nio_raw.py\nio_tiff.py\nio_xisf.py\nio_ser.py]
        PLAN[planetary.py + io_avi.py]
    end

    subgraph Calibration[Calibration and quality]
        CAL[frame_processor.py]
        BIAS[master bias / dark / flat generation]
        Q[quality.py + star_detect.py]
        HOT[debayer.py + banding.py + vignette_calib.py + vignette_learn.py]
        GPU[gpu_context.py + astro_native Rust kernels]
    end

    subgraph Phase2[Registration and alignment]
        REG[registration.py]
        AFF[affine_fit.py + phase_correlate.py + blind_match.py]
        TRANS[transparency.py + distortion.py]
    end

    subgraph Phase3[Stacking and merge]
        STORE[frame_store.py]
        STACK[stacking.py + proper_coadd.py + full_field.py]
        MERGE[merge.py]
        MOS[mosaic.py]
        CMP[channel_combine.py]
    end

    subgraph Phase4[Post-processing]
        POST[postprocess.py]
        BG[background.py]
        DENO[denoising.py + wavelet.py]
        NN[nn_denoise.py + survey_fusion.py]
        PSF[psf_deconvolution.py]
        STAR[star_removal.py + star_n2n.py + star_repair.py]
        IMG[exposure_fusion.py + source_separation.py]
    end

    subgraph Analysis[Scientific analysis and outputs]
        COL[color_calibrate.py + photometric_calibration.py]
        PHOTO[photometry.py + photometry_timeseries.py + photometry_core.py]
        CHECK[field_check.py + difference_imaging.py + moving_objects.py]
        SPEC[spectrum.py + spectrum_cli.py]
        SOLVE[plate_solve.py + local_solve.py + wcs.py]
        NET[net_query.py + gaia_cache.py + release check]
        REPORT[session_report.py + quality_sweep.py + annotation.py]
        OUT[Output FITS / previews / CSV / reports]
    end

    U --> CLI
    U --> APP
    CLI --> AUTO
    APP --> CLI
    APP --> NET
    AUTO --> CFG

    CLI --> FR
    CLI --> PLAN
    CLI --> SPEC
    APP --> SPEC
    IO --> SPEC
    CLI --> PIPE
    FR --> IO
    FR --> INFO
    IO --> CAL
    INFO --> SOLVE

    CAL --> BIAS
    CAL --> HOT
    CAL --> Q
    CAL --> GPU

    Q --> REG
    REG --> AFF
    REG --> TRANS

    CAL --> STORE
    STORE --> STACK
    REG --> STACK
    STACK --> MERGE
    STACK --> MOS
    STACK --> CMP

    STACK --> COL
    COL --> POST
    POST --> BG
    POST --> DENO
    POST --> NN
    POST --> PSF
    POST --> STAR
    POST --> IMG

    SOLVE --> COL
    SOLVE --> PHOTO
    STACK --> PHOTO
    STACK --> CHECK
    CHECK --> REPORT
    PLAN --> OUT
    PHOTO --> REPORT
    NET --> SOLVE
    STACK --> OUT
    POST --> OUT
    REPORT --> OUT

    classDef entry fill:#dbeafe,stroke:#1d4ed8,stroke-width:1px;
    classDef input fill:#dcfce7,stroke:#16a34a,stroke-width:1px;
    classDef core fill:#fef3c7,stroke:#d97706,stroke-width:1px;
    classDef output fill:#fce7f3,stroke:#db2777,stroke-width:1px;
    classDef ext fill:#ede9fe,stroke:#7c3aed,stroke-width:1px;

    class U,CLI,APP,PIPE,AUTO,CFG entry;
    class FR,INFO,IO,PLAN input;
    class CAL,BIAS,Q,HOT,GPU,REG,AFF,TRANS,STORE,STACK,MERGE,MOS,CMP,POST,BG,DENO,NN,PSF,STAR,IMG core;
    class COL,PHOTO,CHECK,SOLVE,NET,REPORT,OUT output;
```

## Layered view

The project is built around a four-phase pipeline:

1. Input discovery and calibration
   - File format readers load FITS, camera RAW, TIFF, XISF and SER frames. Video of a planet, the Moon or the Sun (SER or uncompressed AVI) can go to its own stacker instead (`planetary.py`, `--planetary-align`).
   - Phase 1 normalizes channel-first RGB FITS cubes `(3, H, W)` to its internal channel-last `(H, W, 3)` layout.
   - `frame_discovery.py` classifies lights, darks, flats and bias frames; `filter_sets.py` recognises mono cameras and filter sets.
   - `frame_processor.py` runs the per-frame processing queue and quality scoring.

2. Registration
   - `registration.py` aligns frames onto a common coordinate system using star matching, phase correlation and, on by default, a session-wide distortion model or per-frame elastic correction where it helps.
   - `affine_fit.py`, `phase_correlate.py`, and `blind_match.py` handle rigid transforms and unknown-rotation recovery.

3. Stacking and merging
   - `stacking.py` combines aligned frames into the linear master stack; `proper_coadd.py` then recombines them weighted by each frame's own star shape, and `full_field.py` adds the area around the common crop.
   - `frame_store.py` decides whether the frame arrays live in RAM or in temporary files.
   - `merge.py` merges prior stacks into a larger hierarchical or multi-session result.
   - `mosaic.py` and `channel_combine.py` extend the stack into combined outputs and colour workflows.

4. Post-processing and analysis
   - `color_calibrate.py` sets the colour of the linear stack from Gaia stars before post-processing.
   - `postprocess.py` orchestrates background extraction, denoising (classical or the learned `nn_denoise.py`), star repair, deconvolution, and local contrast.
   - `photometry.py`, `plate_solve.py`, and `session_report.py` produce scientific and reporting outputs.
   - `spectrum.py` measures a star's spectrum from raw frames taken through a grating (the `spectrum` subcommand and the desktop app's *File > Star spectrum…*). It runs outside the four phases: it measures each frame by itself and aligns the measured curves along the spectrum, not the frames on the field stars.
   - `net_query.py` and `gaia_cache.py` supply external catalog and WCS information when available.

## Key architectural principles

- Bounded memory: raw frames are processed and released a few at a time, and the aligned frames stay in RAM only when they fit.
- Modular pipeline: each phase is implemented in a dedicated module family with a clear responsibility boundary.
- Native acceleration: the hot paths can use `ext/astro_native` Rust kernels while falling back to NumPy/SciPy implementations.
- Desktop + CLI integration: the same pipeline is exposed via the terminal and the native desktop GUI, which runs each job in a process of its own.
- Desktop release checks run in the background and deliver any update notice to the window through a Qt signal.
- Scientific extension: the stack is not just an image combine; it also supports plate solving, photometry, noise validation, and reporting.
