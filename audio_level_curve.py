#!/usr/bin/env python3
"""
Compute a slowly-varying gain curve that levels the loudness of an audio file.

Stage 1 of the audio auto-leveling workflow. Measures EBU R128 / ITU-R BS.1770
K-weighted loudness over time, smooths it with a kernel of a specified mean
weighting distance, and turns the result into a gain curve that can be applied
as a volume fader. Stage 2 (curve_to_dawproject.py) carries the curve into
Cubase.

Usage:
    python audio_level_curve.py INPUT_AUDIO [options]

Examples:
    # Default: pull down anything above -18 LUFS, leave quieter passages alone
    python audio_level_curve.py "data/input/N47 2026-09-17-04.wav"

    # Gentler ride, one-minute-boxcar-equivalent smoothing
    python audio_level_curve.py song.wav --mean-distance 15 --smoothing-method boxcar

    # Two-sided leveling toward a target
    python audio_level_curve.py song.wav --mode both --target-lufs -20
"""

import argparse
import json
import os
import shutil
import sys

import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter1d
from scipy.signal import resample_poly, sosfilt, sosfilt_zi

import audio_smoothing

DESCRIPTION = """\
Compute a gain curve that levels the loudness of an audio file.

Loudness is measured as EBU R128 / ITU-R BS.1770 K-weighted LUFS over short
overlapping blocks, then smoothed with a kernel specified by its MEAN WEIGHTING
DISTANCE -- the average distance of the kernel's weight from its center. For a
boxcar this is a quarter of the full width, so a one-minute boxcar is
--mean-distance 15. Every method is normalized the same way, so the same
--mean-distance smooths by the same amount whichever --smoothing-method you pick.

The gain is then target minus smoothed loudness, clamped according to --mode.
The default mode is cut-only: passages quieter than the target are left exactly
alone and only louder passages are pulled down, so the target acts as a ceiling.

By default the target is derived from the audio rather than given as a number.
--target-fraction says how much of the time the volume should be reduced, and
the target is placed at the matching quantile of the smoothed loudness. The
default of 0.25 reduces the volume a quarter of the time. Because it adapts to
the material, the same setting means the same thing on every file. Use
--target-lufs instead to anchor to an absolute level across several files.

This tool only rides the volume. It does not limit, normalize, or otherwise set
the peak level -- those are a separate concern and belong in a separate step,
applied after this one.
"""

EPILOG = """\
outputs (written to data/output/, named {input}_{tag}_*):
  ..._gain_curve.csv     full-resolution analysis, one row per block
  ..._gain_points.csv    decimated automation points -- input to stage 2
  ..._leveled.wav        preview render, a WAV at the source rate in the
                         source's sample format (see --output-format)
  ..._plot.png           loudness before, loudness after, the gain curve, and
                         the peak level in a sliding window before and after
  ..._config.json        every parameter used for this run

The tag encodes the settings that shape the curve -- mode, target, kernel and
mean distance -- so "song_cf25_gau1_leveled.wav" is a cut-only ride reducing
the volume 25% of the time, gaussian smoothing with a 1 s mean weighting
distance. An absolute target appears instead as "song_c28_gau1_*". Use --tag
to name a run yourself.

The preview is rendered by interpolating the DECIMATED points exactly the way a
DAW interpolates an automation envelope, so what you hear is what Cubase will
do -- not a higher-resolution approximation of it.

Nothing is resampled and no bit depth is reduced anywhere in this pipeline. The
preview is written at the source sample rate and, by default, in the source's
sample format: a 24-bit WAV in gives a 24-bit WAV out. A lossy source (MP3,
Ogg) has no bit depth and gives 32-bit float. --output-format float keeps the
gained audio unrequantized; integer output stops with an error rather than clip
if any sample would reach full scale.

This tool does not limit or normalize. If the ride leaves the result too hot or
too quiet, that is a job for a separate limiting or normalizing step run
afterwards.

Every run also reports how much headroom is left before 0 dBFS, using an
inter-sample (true) peak by default. That is a report only; nothing acts on it.

examples:
  # defaults: reduce the volume 25% of the time, 1 s mean weighting distance
  python audio_level_curve.py "data/input/N47 2026-09-17-04.wav"

  # ride harder, and let the curve move faster

  # anchor to an absolute level instead of deriving one from the audio
  python audio_level_curve.py song.mp3 --target-lufs -16 --mean-distance 30

  python audio_level_curve.py song.wav --mode both --smoothing-method loess
"""

# ITU-R BS.1770-4 K-weighting, stage 1: high-frequency shelf.
SHELF_F0 = 1681.974450955533
SHELF_G_DB = 3.999843853973347
SHELF_Q = 0.7071752369554196
SHELF_VB_EXPONENT = 0.4996667741545416

# ITU-R BS.1770-4 K-weighting, stage 2: high-pass.
HIGHPASS_F0 = 38.13547087602444
HIGHPASS_Q = 0.5003270373238773

# Offset in the BS.1770 loudness equation.
LOUDNESS_OFFSET_DB = -0.691

# Per-channel weights for the loudness sum. Left and right are unity; this
# workflow does not handle surround layouts.
CHANNEL_WEIGHT = 1.0

READ_BLOCK_FRAMES = 1 << 18

# The plot's peak panel shows the loudest peak within a sliding window as wide
# as the boxcar with the same mean weighting distance as the smoothing (a
# boxcar's mean weighting distance is a quarter of its width), so the window
# matches the time scale on which the ride can respond.
BOXCAR_WIDTH_PER_MEAN_DISTANCE = 4.0

# Default fraction of the audible time spent under volume reduction.
DEFAULT_TARGET_FRACTION = 0.25

# Where the loudest point of the finished curve is placed, in dBFS.
DEFAULT_PEAK_DBFS = -0.1

# Largest boost allowed by default. Boosting lifts the noise floor with the
# signal, so this stays finite. Cutting does not, so it is unlimited by
# default -- see DEFAULT_MAX_CUT_DB.
DEFAULT_MAX_BOOST_DB = 12.0

# No limit on how far the ride may pull the level down.
DEFAULT_MAX_CUT_DB = float("inf")

# Cubase's fader maximum. Gains above this cannot be represented on a Cubase
# volume fader, so the run warns when the curve exceeds it.
CUBASE_FADER_MAX_DB = 12.0

# --output-format choices and the libsndfile subtypes they write. "same" takes
# the source's subtype (see resolve_output_subtype).
OUTPUT_FORMATS = {
    "pcm16": "PCM_16",
    "pcm24": "PCM_24",
    "pcm32": "PCM_32",
    "float": "FLOAT",
    "double": "DOUBLE",
}

# Lossy codecs have no bit depth: they decode to floating point, so "same"
# writes those as 32-bit float.
LOSSY_SUBTYPES = ("MPEG_LAYER_I", "MPEG_LAYER_II", "MPEG_LAYER_III", "VORBIS", "OPUS")

FLOAT_SUBTYPES = ("FLOAT", "DOUBLE")

# Oversampling factor for the true-peak report. ITU-R BS.1770-4 Annex 2 calls
# for at least 4x at 48 kHz. Analysis only; never applied to written audio.
TRUE_PEAK_OVERSAMPLE = 4

# Source frames of context carried between blocks so the oversampling filter
# does not see an artificial edge. Far longer than the filter itself needs.
TRUE_PEAK_OVERLAP = 1024

# The input counts as clipped where one channel holds at least this many
# consecutive samples at full scale. A single full-scale sample can be a real
# peak from a limiter set to 0 dBFS; a limiter cannot hold several in a row,
# but cutting off a signal that went over full scale does.
CLIP_RUN_SAMPLES = 3

# Bits per sample of the integer subtypes, which fix where full scale is.
INTEGER_BITS = {"PCM_S8": 8, "PCM_U8": 8, "PCM_16": 16, "PCM_24": 24, "PCM_32": 32}


def k_weighting_sos(sample_rate):
    """Second-order sections for the BS.1770 K-weighting filter."""
    k = np.tan(np.pi * SHELF_F0 / sample_rate)
    vh = 10.0 ** (SHELF_G_DB / 20.0)
    vb = vh**SHELF_VB_EXPONENT
    denom = 1.0 + k / SHELF_Q + k * k
    shelf = [
        (vh + vb * k / SHELF_Q + k * k) / denom,
        2.0 * (k * k - vh) / denom,
        (vh - vb * k / SHELF_Q + k * k) / denom,
        1.0,
        2.0 * (k * k - 1.0) / denom,
        (1.0 - k / SHELF_Q + k * k) / denom,
    ]

    k = np.tan(np.pi * HIGHPASS_F0 / sample_rate)
    denom = 1.0 + k / HIGHPASS_Q + k * k
    highpass = [
        1.0,
        -2.0,
        1.0,
        1.0,
        2.0 * (k * k - 1.0) / denom,
        (1.0 - k / HIGHPASS_Q + k * k) / denom,
    ]

    return np.array([shelf, highpass], dtype=float)


def measure_block_power(path, hop_frames):
    """
    Stream the file and accumulate, per hop-sized bin, the K-weighted mean
    square summed over channels.

    Returns (weighted_mean_square, info).
    """
    info = sf.info(path)
    sos = k_weighting_sos(info.samplerate)
    n_bins = int(np.ceil(info.frames / hop_frames))

    power_sum = np.zeros(n_bins)
    counts = np.zeros(n_bins)

    handle = sf.SoundFile(path)
    n_channels = handle.channels
    # One filter state per channel, initialized to the steady-state response of
    # the first sample so the filter does not ring in at t=0.
    state = None
    offset = 0

    for block in handle.blocks(blocksize=READ_BLOCK_FRAMES, dtype="float64", always_2d=True):
        if state is None:
            zi = sosfilt_zi(sos)
            state = zi[:, :, None] * block[0][None, None, :]
        filtered, state = sosfilt(sos, block, axis=0, zi=state)

        square = CHANNEL_WEIGHT * np.sum(filtered * filtered, axis=1)
        bins = (np.arange(len(block)) + offset) // hop_frames

        power_sum += np.bincount(bins, weights=square, minlength=n_bins)[:n_bins]
        counts += np.bincount(bins, minlength=n_bins)[:n_bins]
        offset += len(block)

    handle.close()

    if np.any(counts == 0):
        raise ValueError("internal error: empty loudness bin")
    return power_sum / counts, info


def check_clipping(path):
    """
    Look for clipping in the input, and in a float input for samples above
    full scale.

    Clipping is a run of CLIP_RUN_SAMPLES or more consecutive samples in one
    channel sitting exactly at full scale. That is what an integer file holds
    when the signal written to it went over 0 dBFS. For an integer subtype,
    full scale is the largest positive code or the most negative one. For a
    float subtype it is exactly +-1.0, where something upstream cut the signal
    off. A float file can also hold samples above 1.0. Those are not clipped
    in the file, but the same mix written as an integer file would be, so they
    are counted separately.

    Returns a dict, or None for a subtype with no defined full scale (lossy
    codecs and other encodings).
    """
    info = sf.info(path)
    if info.subtype in INTEGER_BITS:
        half = 2.0 ** (INTEGER_BITS[info.subtype] - 1)
        # Read as float, the largest positive code is (half - 1) / half and
        # the most negative is -1.0.
        full_scale = (half - 1.0) / half
    elif info.subtype in FLOAT_SUBTYPES:
        full_scale = 1.0
    else:
        return None

    at_full_scale = [[] for _ in range(info.channels)]
    over_count = 0
    peak = 0.0
    offset = 0
    handle = sf.SoundFile(path)
    for block in handle.blocks(blocksize=READ_BLOCK_FRAMES, dtype="float64", always_2d=True):
        magnitude = np.abs(block)
        if info.subtype in FLOAT_SUBTYPES:
            hits = magnitude == full_scale
            over_count += int(np.count_nonzero(magnitude > full_scale))
        else:
            hits = magnitude >= full_scale
        for channel in range(info.channels):
            at_full_scale[channel].append(np.flatnonzero(hits[:, channel]) + offset)
        peak = max(peak, float(magnitude.max()))
        offset += len(block)
    handle.close()

    # Runs of consecutive sample indices, per channel. Collecting the indices
    # first lets a run cross a block boundary without any bookkeeping.
    run_starts, run_lengths = [], []
    for indices in at_full_scale:
        indices = np.concatenate(indices)
        if len(indices) == 0:
            continue
        breaks = np.flatnonzero(np.diff(indices) != 1) + 1
        run_starts.append(indices[np.concatenate([[0], breaks])])
        run_lengths.append(np.diff(np.concatenate([[0], breaks, [len(indices)]])))
    starts = np.concatenate(run_starts) if run_starts else np.zeros(0, dtype=np.int64)
    lengths = np.concatenate(run_lengths) if run_lengths else np.zeros(0, dtype=np.int64)
    clipped = lengths >= CLIP_RUN_SAMPLES
    starts, lengths = starts[clipped], lengths[clipped]

    minutes = np.unique(starts // (60 * info.samplerate))
    return {
        "runs": int(len(lengths)),
        "samples": int(lengths.sum()),
        "longest_run_samples": int(lengths.max()) if len(lengths) else 0,
        "first_s": float(starts.min() / info.samplerate) if len(starts) else None,
        "minutes_affected": int(len(minutes)),
        "minutes_total": int(np.ceil(info.frames / (60 * info.samplerate))),
        "samples_over_full_scale": over_count,
        "sample_peak_dbfs": float(20.0 * np.log10(max(peak, 1e-30))),
        "samplerate": info.samplerate,
    }


def describe_clipping(clip):
    """Terminal lines for the result of check_clipping."""
    if clip is None:
        return ["  clipping check: not available for this format"]
    lines = []
    if clip["runs"]:
        longest = clip["longest_run_samples"]
        lines += [
            f"  WARNING: THE INPUT IS CLIPPED. {clip['runs']} runs of "
            f"{CLIP_RUN_SAMPLES}+ samples at full scale ({clip['samples']} samples),",
            f"    longest {longest} samples ({1000.0 * longest / clip['samplerate']:.1f} ms), "
            f"in {clip['minutes_affected']} of {clip['minutes_total']} minutes, "
            f"first at {format_minutes(clip['first_s'])}.",
            "    Leveling turns the clipped peaks down but cannot restore them.",
            "    Look for gain added after the limiter (e.g. the output fader) and export again.",
        ]
    if clip["samples_over_full_scale"]:
        lines += [
            f"  NOTE: {clip['samples_over_full_scale']} samples above 0 dBFS "
            f"(sample peak {clip['sample_peak_dbfs']:+.2f} dBFS).",
            "    This float file holds them without clipping and the makeup brings them down,",
            "    but an integer export of the same mix would clip. If a limiter should have",
            "    caught them, look for gain added after it.",
        ]
    if not lines:
        lines = [f"  no clipping (no run of {CLIP_RUN_SAMPLES}+ samples at full scale)"]
    return lines


def momentary_loudness(mean_square, blocks_per_window):
    """
    Centered moving average of the per-bin mean square over the analysis
    window, converted to LUFS. Partial windows at the edges are normalized by
    the number of bins actually covered, so the series is not biased toward
    silence at the start and end.
    """
    if len(mean_square) < blocks_per_window:
        raise ValueError(
            f"the file holds {len(mean_square)} blocks, fewer than one "
            f"{blocks_per_window}-block analysis window"
        )
    # mode="same" gives bin i the window of bins i - n//2 through
    # i + (n - 1)//2. For odd n that is exactly centered on bin i; for even n
    # (the default 0.4 s window over 0.1 s bins) whole bins cannot be
    # centered, and the window sits half a bin early.
    kernel = np.ones(blocks_per_window)
    total = np.convolve(mean_square, kernel, mode="same")
    count = np.convolve(np.ones(len(mean_square)), kernel, mode="same")
    mean = total / count
    with np.errstate(divide="ignore"):
        return LOUDNESS_OFFSET_DB + 10.0 * np.log10(np.maximum(mean, 1e-30))


def douglas_peucker(times, values, tolerance):
    """Indices of the points that approximate the curve within tolerance."""
    keep = np.zeros(len(times), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(times) - 1)]

    while stack:
        lo, hi = stack.pop()
        if hi <= lo + 1:
            continue
        span = times[hi] - times[lo]
        if span <= 0:
            continue
        slope = (values[hi] - values[lo]) / span
        segment = slice(lo + 1, hi)
        deviation = np.abs(
            values[segment] - (values[lo] + slope * (times[segment] - times[lo]))
        )
        worst = int(np.argmax(deviation))
        if deviation[worst] > tolerance:
            split = lo + 1 + worst
            keep[split] = True
            stack.append((lo, split))
            stack.append((split, hi))

    return np.flatnonzero(keep)


def _accumulate_bin_peaks(bin_peaks, values, first_index, bin_size):
    """
    Fold per-sample magnitudes into per-bin maxima. values[k] is global sample
    first_index + k, and bin b holds global samples [b * bin_size, (b + 1) * bin_size).
    """
    first_bin = first_index // bin_size
    last_bin = (first_index + len(values) - 1) // bin_size
    edges = np.arange(first_bin, last_bin + 1) * bin_size - first_index
    edges[0] = 0
    maxima = np.maximum.reduceat(values, edges)
    span = slice(first_bin, last_bin + 1)
    bin_peaks[span] = np.maximum(bin_peaks[span], maxima)


def measure_bin_peaks(path, point_times, point_gain_linear, hop_frames, n_bins, mode="true"):
    """
    Peak of each hop-sized bin, for the source and for the source with the
    gain curve applied (using the same point interpolation as the render).
    The bins are the loudness bins of measure_block_power.

    mode="true" reports the inter-sample (true) peak: the signal is oversampled
    by TRUE_PEAK_OVERSAMPLE so that peaks of the reconstructed waveform falling
    between samples are counted. This is the loudest point a converter will
    actually produce, and it can sit meaningfully above the highest sample.
    mode="sample" reports only the highest sample, which is cheaper.

    This is measurement only. Nothing here changes the audio -- the result is
    reported so the caller knows how much headroom is left, and where the
    loudest peaks are; the oversampled signal is discarded.

    Returns (source_bin_peaks, leveled_bin_peaks), linear.
    """
    if mode not in ("true", "sample"):
        raise ValueError(f"unknown peak mode: {mode!r}")

    handle = sf.SoundFile(path)
    offset = 0
    source_peaks = np.zeros(n_bins)
    leveled_peaks = np.zeros(n_bins)

    # True-peak mode oversamples chunk by chunk, and the oversampling filter
    # rings wherever a chunk is cut off. So every sample is measured only with
    # TRUE_PEAK_OVERLAP samples of real audio on both sides: each chunk is
    # context (already measured), pending (read but held back from the last
    # chunk) and the new block, and its last TRUE_PEAK_OVERLAP samples are
    # held back in turn. Silence before the file and after its last sample is
    # the file's real edge, so it is measured against as is.
    context = np.zeros((TRUE_PEAK_OVERLAP, handle.channels))
    pending = np.zeros((0, handle.channels))

    for block in handle.blocks(blocksize=READ_BLOCK_FRAMES, dtype="float64", always_2d=True):
        if mode == "sample":
            times = (np.arange(len(block)) + offset) / handle.samplerate
            gain = np.interp(times, point_times, point_gain_linear)
            source = block
            leveled = block * gain[:, None]
            first_index, bin_size = offset, hop_frames
        else:
            last = offset + len(block) == handle.frames
            chunk = np.concatenate([context, pending, block])
            measured_from = len(context)
            measured_to = len(chunk) if last else len(chunk) - TRUE_PEAK_OVERLAP
            # File index of the first pending sample, the first one measured here.
            first_measured = offset - len(pending)
            chunk_start = first_measured - len(context)
            times = (np.arange(len(chunk)) + chunk_start) / handle.samplerate
            gain = np.interp(times, point_times, point_gain_linear)
            keep = slice(measured_from * TRUE_PEAK_OVERSAMPLE, measured_to * TRUE_PEAK_OVERSAMPLE)
            source = resample_poly(chunk, TRUE_PEAK_OVERSAMPLE, 1, axis=0)[keep]
            leveled = resample_poly(chunk * gain[:, None], TRUE_PEAK_OVERSAMPLE, 1, axis=0)[keep]
            first_index = first_measured * TRUE_PEAK_OVERSAMPLE
            bin_size = hop_frames * TRUE_PEAK_OVERSAMPLE
            context = chunk[measured_to - TRUE_PEAK_OVERLAP:measured_to]
            pending = chunk[measured_to:]
        _accumulate_bin_peaks(source_peaks, np.max(np.abs(source), axis=1), first_index, bin_size)
        _accumulate_bin_peaks(leveled_peaks, np.max(np.abs(leveled), axis=1), first_index, bin_size)
        offset += len(block)

    if len(pending):
        raise ValueError(
            f"internal error: {len(pending)} samples never measured; the file "
            f"reports {handle.frames} frames but {offset} were read"
        )

    handle.close()
    return source_peaks, leveled_peaks


def window_max_db(bin_peaks, window_s, hop_s):
    """
    Peak level in dBFS within a centered window of window_s around each bin,
    rounded to an odd number of bins so the window is symmetric.
    """
    half = int(round(0.5 * window_s / hop_s))
    windowed = maximum_filter1d(bin_peaks, size=2 * half + 1, mode="nearest")
    with np.errstate(divide="ignore"):
        return 20.0 * np.log10(windowed)


def resolve_output_subtype(output_format, source_subtype):
    """
    libsndfile subtype for the preview WAV. "same" keeps the source's sample
    format; a lossy source has none and gets 32-bit float. Any other source
    format a WAV cannot hold is an error, so nothing is chosen silently.
    """
    if output_format != "same":
        return OUTPUT_FORMATS[output_format]
    if source_subtype in LOSSY_SUBTYPES:
        return "FLOAT"
    if not sf.check_format("WAV", source_subtype):
        raise ValueError(
            f"the source format {source_subtype} cannot be written to a WAV; "
            f"choose one with --output-format ({', '.join(OUTPUT_FORMATS)})"
        )
    return source_subtype


def render_preview(path, out_path, point_times, point_gain_linear, subtype):
    """
    Apply the gain curve and write the result. The gain is interpolated
    linearly between the decimated points, matching how a DAW draws an
    automation envelope, so the preview reflects what the DAWproject will do.

    An integer subtype cannot hold a sample at or beyond full scale, so if the
    gained audio reaches it the partial file is deleted and the run stops,
    rather than writing a clipped (or wrapped) file.
    """
    source = sf.SoundFile(path)
    target = sf.SoundFile(
        out_path,
        mode="w",
        format="WAV",
        samplerate=source.samplerate,
        channels=source.channels,
        subtype=subtype,
    )

    offset = 0
    peak = 0.0
    for block in source.blocks(blocksize=READ_BLOCK_FRAMES, dtype="float64", always_2d=True):
        times = (np.arange(len(block)) + offset) / source.samplerate
        gain = np.interp(times, point_times, point_gain_linear)
        scaled = block * gain[:, None]
        block_peak = float(np.max(np.abs(scaled)))
        if subtype not in FLOAT_SUBTYPES and block_peak >= 1.0:
            target.close()
            source.close()
            os.remove(out_path)
            raise ValueError(
                f"the leveled audio reaches {20.0 * np.log10(block_peak):+.2f} dBFS "
                f"at {offset / source.samplerate:.1f} s, which {subtype} cannot hold "
                f"without clipping; lower --peak-dbfs or use --output-format float"
            )
        peak = max(peak, block_peak)
        target.write(scaled)
        offset += len(block)

    source.close()
    target.close()
    return peak


def format_minutes(seconds):
    """m:ss.s, the way a DAW timeline reads."""
    minutes, rest = divmod(seconds, 60.0)
    return f"{int(minutes)}:{rest:04.1f}"


def write_plot(out_path, times, lufs_raw, lufs_smooth, gain_db, target_lufs,
               gate_lufs, valid, title, makeup_db, peak_window_s,
               source_peak_db, leveled_peak_db, peak_target_dbfs, limiting_time_s,
               peak_mode):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    minutes = times / 60.0
    figure, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)

    # Scale the loudness axes to the audible material. A single block of
    # digital silence measures around -300 LUFS and would otherwise compress
    # everything of interest into a sliver.
    audible = lufs_raw[valid]
    low = min(np.percentile(audible, 0.5), lufs_smooth.min(), target_lufs) - 4.0
    high = max(np.percentile(audible, 99.9), lufs_smooth.max(), target_lufs) + 4.0

    axes[0].plot(minutes, lufs_raw, lw=0.5, color="0.7", label="measured (momentary)")
    axes[0].plot(minutes, lufs_smooth, lw=1.8, color="C0", label="smoothed")
    axes[0].axhline(target_lufs, color="C3", ls="--", lw=1.2, label=f"target {target_lufs:g} LUFS")
    if gate_lufs > low:
        axes[0].axhline(gate_lufs, color="0.5", ls=":", lw=1.0, label=f"gate {gate_lufs:g} LUFS")
    if not valid.all():
        axes[0].fill_between(
            minutes, low, high, where=~valid, color="C1", alpha=0.35, label="gated"
        )
    axes[0].set_ylim(low, high)
    axes[0].set_ylabel("loudness (LUFS)")
    axes[0].legend(loc="lower right", fontsize=8, ncol=2)
    axes[0].set_title(title)

    axes[1].plot(minutes, gain_db, lw=1.5, color="C2")
    axes[1].axhline(0.0, color="0.4", lw=0.8)
    axes[1].set_ylabel("gain (dB)")

    axes[2].plot(minutes, lufs_raw + gain_db, lw=0.5, color="0.7", label="measured + gain")
    axes[2].plot(minutes, lufs_smooth + gain_db, lw=1.8, color="C0", label="smoothed + gain")
    # The gain includes any constant makeup, so the result sits makeup_db
    # above the target the ride aimed at. Shift both the reference line and
    # the axis by the same amount, keeping the vertical scale identical to
    # the panel above so the two can be read against each other.
    axes[2].axhline(target_lufs + makeup_db, color="C3", ls="--", lw=1.2,
                    label=f"target {target_lufs + makeup_db:.1f} LUFS")
    axes[2].set_ylim(low + makeup_db, high + makeup_db)
    axes[2].set_ylabel("resulting loudness (LUFS)")
    axes[2].legend(loc="lower right", fontsize=8)

    # Peak level within a sliding window, before and after leveling. "After"
    # includes the makeup, so where it touches the peak ceiling is the passage
    # that limits how loud the whole file can be made.
    axes[3].plot(minutes, source_peak_db, lw=1.0, color="0.55", label="source")
    axes[3].plot(minutes, leveled_peak_db, lw=1.4, color="C0", label="leveled")
    axes[3].axhline(0.0, color="0.4", lw=0.8)
    if peak_target_dbfs is not None:
        axes[3].axhline(peak_target_dbfs, color="C3", ls="--", lw=1.2,
                        label=f"peak ceiling {peak_target_dbfs:g} dBFS")
    audible_peaks = np.concatenate([source_peak_db[valid], leveled_peak_db[valid]])
    peak_low = np.percentile(audible_peaks, 0.5) - 1.0
    peak_high = max(0.0, audible_peaks.max()) + 1.0
    axes[3].set_ylim(peak_low, peak_high)
    axes[3].set_ylabel(f"{peak_mode} peak in\n{peak_window_s:g} s window (dBFS)")
    axes[3].set_xlabel("time (minutes)")

    for axis in axes:
        axis.axvline(limiting_time_s / 60.0, color="C3", ls=":", lw=1.0)
    axes[3].plot([], [], color="C3", ls=":", lw=1.0,
                 label=f"limiting peak at {format_minutes(limiting_time_s)}")
    axes[3].legend(loc="lower right", fontsize=8, ncol=2)

    for axis in axes:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(out_path, dpi=120)
    plt.close(figure)


MODE_CODE = {"cut-only": "c", "both": "b", "boost-only": "o"}


def build_tag(mode, target_lufs, target_fraction, method, mean_distance_s,
              peak_dbfs, makeup):
    """
    Short suffix encoding the settings that change the curve, so two runs with
    different settings cannot overwrite each other and a repeat of the same
    settings lands on the same files.
    """
    if target_fraction is not None:
        target_part = f"f{target_fraction * 100:g}"
    else:
        target_part = f"{abs(target_lufs):g}"
    peak_part = {
        "none": "pkoff",
        "curve": f"pk{abs(peak_dbfs):g}",
        "clip-gain": f"cg{abs(peak_dbfs):g}",
    }[makeup]
    return f"{MODE_CODE[mode]}{target_part}_{method[:3]}{mean_distance_s:g}_{peak_part}"


def main():
    parser = argparse.ArgumentParser(
        prog="audio_level_curve.py",
        description=DESCRIPTION,
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input_file",
        help="input audio file (.wav, .flac, .mp3, or anything libsndfile reads)",
    )
    parser.add_argument(
        "--mode",
        choices=("cut-only", "both", "boost-only"),
        default="cut-only",
        help="cut-only leaves quiet passages alone and only pulls down loud ones; "
        "both levels in each direction; boost-only only lifts quiet passages "
        "(default: %(default)s)",
    )
    target_group = parser.add_mutually_exclusive_group()
    target_group.add_argument(
        "--target-fraction",
        type=float,
        default=None,
        help="set the target from the audio itself, as the fraction of the "
        "time the volume should be reduced: 0.25 puts the target where a "
        "quarter of the material sits above it (default: 0.25)",
    )
    target_group.add_argument(
        "--target-lufs",
        type=float,
        default=None,
        help="set the target as an absolute loudness instead; a ceiling in "
        "cut-only mode. Use when you want the same anchor across files",
    )
    parser.add_argument(
        "--mean-distance",
        type=float,
        default=1.0,
        help="mean weighting distance of the smoothing kernel, in seconds; "
        "equals a quarter of a boxcar's full width (default: %(default)s)",
    )
    parser.add_argument(
        "--smoothing-method",
        choices=audio_smoothing.METHODS,
        default="gaussian",
        help="smoothing kernel shape (default: %(default)s)",
    )
    parser.add_argument(
        "--max-boost-db",
        type=float,
        default=None,
        help="largest gain increase allowed; forced to 0 by --mode cut-only "
        "(default: 12 in --mode both and boost-only)",
    )
    parser.add_argument(
        "--max-cut-db",
        type=float,
        default=None,
        help="largest gain reduction allowed, as a positive number; forced to 0 "
        "by --mode boost-only (default: 12 in --mode both and cut-only)",
    )
    parser.add_argument(
        "--gate-lufs",
        type=float,
        default=-50.0,
        help="blocks quieter than this are excluded from the smoothing, so "
        "silence neither gets boosted nor drags the curve down (default: %(default)s)",
    )
    parser.add_argument(
        "--block-hop",
        type=float,
        default=0.1,
        help="spacing between loudness measurements, in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--block-length",
        type=float,
        default=0.4,
        help="loudness analysis window, in seconds; must be a whole multiple of "
        "--block-hop (default: %(default)s)",
    )
    parser.add_argument(
        "--point-tolerance-db",
        type=float,
        default=0.05,
        help="maximum error allowed when decimating the curve to automation "
        "points (default: %(default)s)",
    )
    parser.add_argument(
        "--peak-dbfs",
        type=float,
        default=DEFAULT_PEAK_DBFS,
        help="place the loudest point of the finished curve here, by adding a "
        "constant to the whole curve; this shifts the level without changing "
        "the shape of the ride (default: %(default)s)",
    )
    parser.add_argument(
        "--makeup",
        choices=("clip-gain", "curve", "none"),
        default="clip-gain",
        help="where the constant makeup gain goes. clip-gain keeps it out of "
        "the automation curve and reports it for you to dial in by hand, so "
        "the envelope stays within a fader's range; curve folds it into the "
        "envelope, which can exceed what a DAW fader allows; none applies no "
        "makeup at all (default: %(default)s)",
    )
    parser.add_argument(
        "--peak-mode",
        choices=("true", "sample"),
        default="true",
        help="how the headroom report measures the peak; true accounts for "
        "inter-sample peaks of the reconstructed waveform, sample looks only "
        "at the highest sample and is faster (default: %(default)s)",
    )
    parser.add_argument(
        "--output-format",
        choices=("same",) + tuple(OUTPUT_FORMATS),
        default="same",
        help="sample format of the _leveled.wav preview; same matches the "
        "input (24-bit in, 24-bit out; a lossy input such as MP3 gives float), "
        "the others force 16-, 24- or 32-bit integer, 32-bit float or 64-bit "
        "float (default: %(default)s)",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="skip the preview render (analysis and curves are still written)",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join("data", "output"),
        help="output directory (default: %(default)s)",
    )
    parser.add_argument(
        "--points-path-file",
        metavar="FILE",
        default=None,
        help="when the run succeeds, write the path of its *_gain_points.csv "
        "to FILE, so a calling script (level_dropped.sh) knows which file this "
        "run made even when other runs write to the same folder",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="suffix distinguishing this run's output files; the default "
        "encodes the settings that change the curve, so different settings "
        "land in different files and a repeat of the same settings overwrites "
        "cleanly (default: e.g. cf25_gau1)",
    )

    args = parser.parse_args()

    # Resolve the gain limits from the mode, refusing silent overrides.
    if args.mode == "cut-only":
        if args.max_boost_db is not None and args.max_boost_db != 0.0:
            parser.error("--mode cut-only implies --max-boost-db 0; remove one of them")
        max_boost_db = 0.0
        max_cut_db = DEFAULT_MAX_CUT_DB if args.max_cut_db is None else args.max_cut_db
    elif args.mode == "boost-only":
        if args.max_cut_db is not None and args.max_cut_db != 0.0:
            parser.error("--mode boost-only implies --max-cut-db 0; remove one of them")
        max_cut_db = 0.0
        max_boost_db = DEFAULT_MAX_BOOST_DB if args.max_boost_db is None else args.max_boost_db
    else:
        max_boost_db = DEFAULT_MAX_BOOST_DB if args.max_boost_db is None else args.max_boost_db
        max_cut_db = DEFAULT_MAX_CUT_DB if args.max_cut_db is None else args.max_cut_db

    # Exactly one way of setting the target; fraction is the default because
    # it adapts to the material, where an absolute value may miss it entirely.
    target_fraction = args.target_fraction
    if target_fraction is None and args.target_lufs is None:
        target_fraction = DEFAULT_TARGET_FRACTION
    if target_fraction is not None:
        if not 0.0 < target_fraction < 1.0:
            parser.error(
                f"--target-fraction is a fraction of the time, strictly between "
                f"0 and 1, got {target_fraction}"
            )
        if args.mode == "boost-only":
            parser.error(
                "--mode boost-only never reduces the volume, so "
                "--target-fraction has no meaning; use --target-lufs"
            )

    if max_cut_db < 0.0:
        parser.error(f"--max-cut-db is a positive magnitude, got {max_cut_db}")
    if max_boost_db < 0.0:
        parser.error(f"--max-boost-db is a positive magnitude, got {max_boost_db}")

    if not os.path.exists(args.input_file):
        parser.error(f"input file not found: {args.input_file}")

    stem = os.path.splitext(os.path.basename(args.input_file))[0]
    tag = args.tag or build_tag(
        args.mode, args.target_lufs, target_fraction, args.smoothing_method,
        args.mean_distance, args.peak_dbfs, args.makeup,
    )
    name_prefix = f"{stem}_{tag}"
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    probe = sf.info(args.input_file)
    output_subtype = resolve_output_subtype(args.output_format, probe.subtype)
    hop_frames = int(round(args.block_hop * probe.samplerate))
    if hop_frames < 1:
        parser.error(f"--block-hop {args.block_hop} is shorter than one sample")
    ratio = args.block_length / args.block_hop
    blocks_per_window = int(round(ratio))
    if abs(ratio - blocks_per_window) > 1e-9 or blocks_per_window < 1:
        parser.error(
            f"--block-length ({args.block_length}) must be a whole multiple of "
            f"--block-hop ({args.block_hop})"
        )

    print("=" * 60)
    print("AUDIO LEVEL CURVE")
    print("=" * 60)
    print(f"  Input:            {args.input_file}")
    print(f"  Format:           {probe.samplerate} Hz, {probe.channels} ch, "
          f"{probe.subtype}, {probe.frames / probe.samplerate:.1f} s")
    print(f"  Mode:             {args.mode}")
    if target_fraction is not None:
        print(f"  Target:           reduce the volume {target_fraction * 100:g}% "
              f"of the time (derived from the audio)")
    else:
        print(f"  Target:           {args.target_lufs:g} LUFS"
              f"{' (ceiling)' if args.mode == 'cut-only' else ''}")
    cut_label = "no limit" if np.isinf(max_cut_db) else f"-{max_cut_db:g} dB"
    print(f"  Gain limits:      +{max_boost_db:g} dB boost / {cut_label} cut")
    print(f"  Gate:             {args.gate_lufs:g} LUFS")
    peak_label = {
        "none": "no makeup applied (headroom reported only)",
        "curve": f"{args.peak_dbfs:+g} dBFS, makeup folded into the curve",
        "clip-gain": f"{args.peak_dbfs:+g} dBFS, makeup reported for clip gain",
    }[args.makeup]
    print(f"  Peak:             {peak_label} ({args.peak_mode} peak)")
    print(f"  Smoothing:        {audio_smoothing.describe(args.smoothing_method, args.mean_distance, args.block_hop)}")
    print(f"  Output:           {output_dir}/{name_prefix}_*")
    print(f"  Preview format:   {output_subtype}"
          f"{' (same as input)' if args.output_format == 'same' else ''}")
    print()

    print("CHECKING THE INPUT FOR CLIPPING")
    clip = check_clipping(args.input_file)
    clip_lines = describe_clipping(clip)
    for line in clip_lines:
        print(line)
    print()

    print("STEP 1: measuring K-weighted loudness")
    mean_square, info = measure_block_power(args.input_file, hop_frames)
    # Each bin is timed at the centre of the samples it actually holds. The
    # last bin is usually partial; timing it as a full bin can put it past the
    # end of the file, after the closing point added in step 4.
    bin_starts = np.arange(len(mean_square)) * hop_frames
    bin_ends = np.minimum(bin_starts + hop_frames, info.frames)
    times = 0.5 * (bin_starts + bin_ends) / info.samplerate
    lufs_raw = momentary_loudness(mean_square, blocks_per_window)
    print(f"  {len(lufs_raw)} blocks, loudness range "
          f"{lufs_raw.min():.1f} to {lufs_raw.max():.1f} LUFS")

    valid = lufs_raw > args.gate_lufs
    gated = int((~valid).sum())
    print(f"  {gated} blocks ({100.0 * gated / len(valid):.1f}%) below the gate")
    if not valid.any():
        raise ValueError(
            f"every block is below the gate of {args.gate_lufs} LUFS; "
            f"the loudest block is {lufs_raw.max():.1f} LUFS"
        )

    print("\nSTEP 2: smoothing")
    lufs_smooth = audio_smoothing.smooth(
        lufs_raw, valid, args.block_hop, args.smoothing_method, args.mean_distance
    )
    print(f"  smoothed loudness range {lufs_smooth.min():.1f} to {lufs_smooth.max():.1f} LUFS")

    print("\nSTEP 3: gain curve")
    if target_fraction is not None:
        # Reduction happens wherever the smoothed loudness exceeds the target,
        # so placing the target at this quantile makes that true for exactly
        # the requested fraction of the audible material. Gated blocks are
        # excluded: there is no audio there to reduce.
        target_lufs = float(np.quantile(lufs_smooth[valid], 1.0 - target_fraction))
        print(f"  target derived from the audio: {target_lufs:.2f} LUFS "
              f"({target_fraction * 100:g}% of the time above it)")
    else:
        target_lufs = args.target_lufs

    ride_db = np.clip(target_lufs - lufs_smooth, -max_cut_db, max_boost_db)
    reduced = ride_db < 0.0
    achieved = float(reduced[valid].mean())
    print(f"  ride range {ride_db.min():+.2f} to {ride_db.max():+.2f} dB")
    print(f"  volume reduced {achieved * 100:.1f}% of the audible time")

    print("\nSTEP 4: decimating to automation points")
    keep = douglas_peucker(times, ride_db, args.point_tolerance_db)
    point_times = times[keep]
    point_ride_db = ride_db[keep]
    # Hold the first and last values out to the ends of the file so the
    # envelope covers the whole timeline.
    duration = info.frames / info.samplerate
    point_times = np.concatenate([[0.0], point_times, [duration]])
    point_ride_db = np.concatenate([[point_ride_db[0]], point_ride_db, [point_ride_db[-1]]])
    print(f"  {len(lufs_raw)} blocks -> {len(point_times)} points "
          f"(tolerance {args.point_tolerance_db:g} dB)")

    print("\nSTEP 5: peak")
    # Measured from the decimated points, so this is the peak of exactly what
    # the DAW envelope will produce, not of a higher-resolution curve.
    source_bin_peaks, ride_bin_peaks = measure_bin_peaks(
        args.input_file, point_times, 10.0 ** (point_ride_db / 20.0),
        hop_frames, len(times), args.peak_mode,
    )
    ride_peak = float(ride_bin_peaks.max())
    limiting_time_s = float(times[np.argmax(ride_bin_peaks)])
    ride_peak_dbfs = 20.0 * np.log10(max(ride_peak, 1e-30))
    headroom_db = -ride_peak_dbfs
    print(f"  {args.peak_mode} peak after the ride: {ride_peak_dbfs:+.2f} dBFS, "
          f"at {format_minutes(limiting_time_s)} ({limiting_time_s:.1f} s)")
    print(f"  headroom before 0 dBFS: {headroom_db:.2f} dB")

    # A single constant, so it shifts the level without changing the shape of
    # the ride. Where it gets applied is what --makeup selects.
    makeup_db = 0.0 if args.makeup == "none" else args.peak_dbfs - ride_peak_dbfs

    # The curve written to CSV (and on to the DAWproject) carries the makeup
    # only in "curve" mode. The preview always renders the finished result, so
    # what you hear is the end state including a clip-gain move you make later.
    curve_makeup_db = makeup_db if args.makeup == "curve" else 0.0
    gain_db = ride_db + curve_makeup_db
    point_gain_db = point_ride_db + curve_makeup_db
    point_gain_linear = 10.0 ** (point_gain_db / 20.0)
    preview_gain_linear = 10.0 ** ((point_ride_db + makeup_db) / 20.0)
    peak_dbfs = ride_peak_dbfs + makeup_db

    if args.makeup == "clip-gain":
        print()
        print(f"  makeup gain to bring the peak to {peak_dbfs:+.2f} dBFS: {makeup_db:+.2f} dB")
        print(f"    _leveled.wav:  already applied, nothing to do")
        print(f"    .dawproject:   ==> APPLY {makeup_db:+.2f} dB OF CLIP GAIN IN CUBASE <==")
        print(f"                   its automation holds the ride only "
              f"({gain_db.min():+.2f} to {gain_db.max():+.2f} dB), which fits any fader")
        print()
    elif args.makeup == "curve":
        print(f"  makeup folded into the curve: {makeup_db:+.2f} dB")
        print(f"  final gain range {gain_db.min():+.2f} to {gain_db.max():+.2f} dB")
        print(f"  final {args.peak_mode} peak: {peak_dbfs:+.2f} dBFS")
        if gain_db.max() > CUBASE_FADER_MAX_DB:
            print(f"  NOTE: the curve peaks at {gain_db.max():+.2f} dB, above Cubase's "
                  f"+{CUBASE_FADER_MAX_DB:g} dB fader maximum; --makeup clip-gain avoids this")
    else:
        print(f"  no makeup applied; curve range {gain_db.min():+.2f} to "
              f"{gain_db.max():+.2f} dB")

    # Per-block peaks in dBFS. "Leveled" is the finished result, ride plus
    # makeup, wherever the makeup ends up being applied.
    with np.errstate(divide="ignore"):
        source_bin_peak_db = 20.0 * np.log10(source_bin_peaks)
        leveled_bin_peak_db = 20.0 * np.log10(ride_bin_peaks) + makeup_db
    peak_window_s = BOXCAR_WIDTH_PER_MEAN_DISTANCE * args.mean_distance
    source_window_peak_db = window_max_db(source_bin_peaks, peak_window_s, args.block_hop)
    leveled_window_peak_db = (
        window_max_db(ride_bin_peaks, peak_window_s, args.block_hop) + makeup_db
    )

    print("\nSTEP 6: writing outputs")
    gain_linear = 10.0 ** (gain_db / 20.0)
    curve_path = os.path.join(output_dir, f"{name_prefix}_gain_curve.csv")
    np.savetxt(
        curve_path,
        np.column_stack([times, lufs_raw, lufs_smooth, gain_db, gain_linear, valid.astype(int),
                         source_bin_peak_db, leveled_bin_peak_db]),
        delimiter=",",
        header="time_s,lufs_raw,lufs_smooth,gain_db,gain_linear,valid,"
               "peak_dbfs_source,peak_dbfs_leveled",
        comments="",
        fmt=["%.6f", "%.4f", "%.4f", "%.5f", "%.8f", "%d", "%.3f", "%.3f"],
    )
    print(f"  {curve_path}")

    points_path = os.path.join(output_dir, f"{name_prefix}_gain_points.csv")
    np.savetxt(
        points_path,
        np.column_stack([point_times, point_gain_db, point_gain_linear]),
        delimiter=",",
        header="time_s,gain_db,gain_linear",
        comments="",
        fmt=["%.6f", "%.5f", "%.8f"],
    )
    print(f"  {points_path}")

    plot_path = os.path.join(output_dir, f"{name_prefix}_plot.png")
    write_plot(
        plot_path, times, lufs_raw, lufs_smooth, ride_db + makeup_db, target_lufs,
        args.gate_lufs, valid,
        f"{stem}  |  {args.mode}, target {target_lufs:.1f} LUFS, "
        f"{args.smoothing_method} d={args.mean_distance:g}s"
        + (f", makeup {makeup_db:+.2f} dB" if makeup_db else ""),
        makeup_db, peak_window_s, source_window_peak_db, leveled_window_peak_db,
        None if args.makeup == "none" else args.peak_dbfs, limiting_time_s,
        args.peak_mode,
    )
    print(f"  {plot_path}")

    preview_path = None
    if not args.no_preview:
        preview_path = os.path.join(output_dir, f"{name_prefix}_leveled.wav")
        rendered_peak = render_preview(
            args.input_file, preview_path, point_times, preview_gain_linear,
            output_subtype,
        )
        print(f"  {preview_path}  (peak {20.0 * np.log10(max(rendered_peak, 1e-30)):+.2f} dBFS)")

    config_path = os.path.join(output_dir, f"{name_prefix}_config.json")
    with open(config_path, "w") as handle:
        json.dump(
            {
                "input_file": args.input_file,
                "tag": tag,
                "source": {
                    "samplerate": info.samplerate,
                    "channels": info.channels,
                    "subtype": info.subtype,
                    "frames": info.frames,
                    "duration_s": info.frames / info.samplerate,
                },
                "mode": args.mode,
                "target_lufs": float(target_lufs),
                "target_fraction": target_fraction,
                "target_from_audio": target_fraction is not None,
                "reduced_fraction_achieved": achieved,
                "mean_distance_s": args.mean_distance,
                "smoothing_method": args.smoothing_method,
                "max_boost_db": max_boost_db,
                "max_cut_db": None if np.isinf(max_cut_db) else max_cut_db,
                "gate_lufs": args.gate_lufs,
                "block_hop_s": args.block_hop,
                "block_length_s": args.block_length,
                "point_tolerance_db": args.point_tolerance_db,
                "peak_mode": args.peak_mode,
                "peak_dbfs_target": args.peak_dbfs,
                "makeup_mode": args.makeup,
                "clip_gain_to_apply_db": (
                    float(makeup_db) if args.makeup == "clip-gain" else 0.0
                ),
                "ride_peak_dbfs": float(ride_peak_dbfs),
                "limiting_peak_time_s": limiting_time_s,
                "plot_peak_window_s": peak_window_s,
                "headroom_db": float(headroom_db),
                "makeup_db": float(makeup_db),
                "leveled_peak_dbfs": float(peak_dbfs),
                "ride_db_min": float(ride_db.min()),
                "ride_db_max": float(ride_db.max()),
                "input_clipping": clip,
                "output_format": args.output_format,
                "preview_subtype": output_subtype,
                "n_blocks": int(len(lufs_raw)),
                "n_points": int(len(point_times)),
                "n_gated_blocks": gated,
                "gain_db_min": float(gain_db.min()),
                "gain_db_max": float(gain_db.max()),
                "outputs": {
                    "gain_curve_csv": curve_path,
                    "gain_points_csv": points_path,
                    "plot_png": plot_path,
                    "preview_wav": preview_path,
                },
            },
            handle,
            indent=2,
        )
    print(f"  {config_path}")

    if args.points_path_file is not None:
        with open(args.points_path_file, "w") as handle:
            handle.write(points_path + "\n")

    # Repeated at the end, where it is still on screen when the run finishes.
    if clip is not None and (clip["runs"] or clip["samples_over_full_scale"]):
        print()
        for line in clip_lines:
            print(line)

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
