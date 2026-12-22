# Native LeJEPA time-series benchmark

The optional adapter uses the model in this repository with the external
[stable-ssl-losses](https://github.com/langotime/stable-ssl-losses) registry.
Place both checkouts and the [Aionoscope](https://github.com/langotime/aionoscope)
source on PYTHONPATH. The generator revision used for this study was
`9d879a4863207f540894deb2c4ab5bd715f885ed`. Use Python 3.12, PyTorch,
NumPy, SciPy, scikit-learn, PyArrow, Hydra, PyYAML, tqdm, psutil and pycatch22.
Set BLAS threads to one for concurrent CPU processes.

## Data

Use the original pilot manifest and the fit and test arrays for historical
diagnostics and duplicate checks. Regenerate these with
`python -m lenepa_pilot.prepare --out pilot --cache cache` if necessary.
Do not use the pilot's prefix-normalized training pools in this study.

Download each ZIP in [ucr.sha256](ucr.sha256) from
`https://www.timeseriesclassification.com/aeon-toolkit/<NAME>.zip` into
`ucr/` and check the digests from the parent directory.
The file list fixes the twelve UCR tasks before inspecting scores. We use
each official TRAIN/TEST split, a stratified development subset from TRAIN,
and linear interpolation including both endpoints. Upsampling can smooth
short signals and change frequency content. We keep every official test
row for the main estimate and separately evaluate the subset without
near matches to pretraining and historical contexts.

From a directory containing the data paths, run

```bash
python -m lenepa_pilot.p0.pools --cache cache --out train --pilot pilot/manifest.json
python -m lenepa_pilot.p0.coverage train coverage.json
python -m lenepa_pilot.p0.tasks train cache pilot ucr tasks
```

BOOM uses disjoint query IDs assigned before windowing, whole-channel
fingerprints and nonoverlapping windows. A source may span multiple queries
or share incidents with others, so results are internal diagnostics. We use
512 observed values to forecast 64 in context standard-deviation units.
The separate historical ridge probe preserves the pilot's prefix transform,
signed log future-mean target and query weighting.

CauKer2M exposes 512-point rows without graph IDs. We reserve raw row
ranges with gaps and sample randomly inside each. The forecasting probe
uses the first 448 values interpolated to 512 and reserves the final 64 as
targets. Both normalization and persistence use the interpolated context.
Report row-weighted error. Contiguous row blocks approximate clusters
without establishing graph independence.

Aionoscope uses separate seeds per split before generating additional noise.
Three active components in the probes hold out the count used to form the
mixture. The underlying component vocabulary overlaps with training.
Recognition indicates membership in a mixture and may exploit changes
in the background. Frequency extrapolation is relative to the fitted probe.
Raw slopes are partly unidentifiable after normalization. Relative slope
divides by observed standard deviation. Noise tests reuse clean fits and
latent IDs across all six corruptions at 0 and 10 dB.

## Training and extraction

The model gathers raw visible patches before centering and scaling each
view. Two local views independently select 10–19 two-patch blocks at a
shared random count per batch. Their original positions index RoPE. A full
window is first. The loss takes the three projected means in view-major
order with no CLS token in the mean. The historical default forward path
remains available for reproduction.

Run the [library launcher](https://github.com/langotime/stable-ssl-losses/pull/1)
with its P0 preset. Set P0_CODE_SHA to the SHA-256 of the exact source archive
before GPU execution. Each mode has its own output root and one writer.
Run the local CPU smoke with `python -m lenepa_pilot.p0.smoke PATH_TO_PRESET`.
Use the baseline and profile modes before training. Each trained arm saves
milestones at 625, 2500 and 5000 and a rolling resume checkpoint every 500
updates and at milestones. A seed, step and source epoch determine the next
sample IDs. We save the loss RNG state separately. Interrupted configurations
reserve their remaining time to prevent an unintended second full allocation.
Reconcile the active attempt with the job log before resuming.

For CPU replay, run `python -m lenepa_pilot.p0.replay --tasks tasks --bank
FEATURE_DIRECTORY --out NEW_DIRECTORY`. Omit the bank for classical features.
Use `--final` only with the full evaluation bank. Fixed L8 mean is primary.
The preliminary 2500-step exposure control stores L8 only. Other readouts
and development selection are secondary. The final test subset sensitivities
retain the original fitted probes. Report query and dataset averages separately.
