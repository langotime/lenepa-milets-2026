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

### Reading complete banks

Run `python -m lenepa_pilot.p0.bank --root matrix --controls controls --tasks
tasks --out results --name ARM_ID` for each completed arm. Use `classic`,
`random-42` and `random-43` for controls. Follow the
[full replay commands](https://github.com/langotime/stable-ssl-losses/blob/feat/time-series-jepa/benchmarks/timeseries/P0.md#cpu-replay-of-the-full-study)
for the training audit and paired statistics. Use the task arrays and model
files associated with the bank. Keep assertions enabled and use separate
output paths when changing a replay. A step-2,500 bank is an exposure control
only when the same arm also finished all 5,000 steps.

The primary predictor standardizes each feature on the fitting rows and uses
logistic regression with C=1 for classes (balanced class weights for the
rare-event task), or ridge with penalty 10 for numbers. The development-only
alternative searches the fixed penalty and its 0.1× and 10× variants across
the saved feature types. Those include pre-final-normalization levels 0–7,
post-normalization level 8, concatenated levels 5–8, last patch, mean of the
last eight, maximum absolute deviation from the patch mean per coordinate,
and projector output. The alternative can select the projector. Report this
as a feature and penalty choice, not an encoder layer sweep alone.

The five-neighbor vote uses cosine similarity with raw, feature-standardized
or whitened features. Whitening uses half the covariance of paired masked-view
differences on fitting data with diagonal loading of 10% of mean variance
plus 1e-10. The auxiliary nonlinear check fits a radial basis kernel ridge
model for frequency, event time and slope. Each prediction file stores row
and group identifiers, ground truth and outputs. Each fit file retains
standardization and fitted model parameters for use with the source bank.
The score file records development choices and feature fingerprints.

The [P0 results](https://github.com/langotime/stable-ssl-losses/blob/feat/time-series-jepa/benchmarks/timeseries/results/summary.md)
cover the ten native LeJEPA recipes. Use the linked seed-specific scores and
paired intervals for interpretation.
