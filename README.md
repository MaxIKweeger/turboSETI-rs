# turboSETI-rs: narrowband Doppler-drift search

**turboSETI-rs** is a command-line tool written in Rust that reads radio-telescope **filterbank** data (SIGPROC `.fil`, or
Breakthrough Listen style HDF5 `.h5`) and searches for **narrowband signals whose frequency drifts
linearly with time** (de-Doppler search). Results are written in the `.dat` text format of
turboSETI. The search runs on the CPU (multi-threaded) or, optionally, on an NVIDIA GPU (CUDA).

> **turboSETI-rs is not the official turboSETI.** It is an independent re-implementation. It is not affiliated with,
> or endorsed by, UC Berkeley SETI Research Center or the authors of
> [turbo_seti](https://github.com/UCBerkeleySETI/turbo_seti). The crate and the executable are named
> `turboSETI-rs` (the Rust library is `turboseti_rs`).

## Naming used in this document

| Name | Meaning | Language | Command |
|---|---|---|---|
| **turboSETI-rs** | this project | Rust (+ CUDA) | `turboSETI-rs` |
| **turboSETI** | the original, official tool by UC Berkeley SETI Research Center ([turbo_seti](https://github.com/UCBerkeleySETI/turbo_seti)), version 2.3.2 in all comparisons | Python | `turboSETI` |

Throughout this document, "turboSETI" alone always means the original Python tool, never this project.

**Status: prototype.** It has been validated on a small number of real files and on synthetic data. It is
not a proven replacement for turboSETI (see [Limitations](#limitations)).

Note: the source code comments and console messages of turboSETI-rs are in French.

## Contents

- [Features](#features)
- [Requirements](#requirements)
- [Build](#build)
- [Usage](#usage)
- [Input formats](#input-formats)
- [Output format](#output-format)
- [ON/OFF cadence analysis](#onoff-cadence-analysis)
- [How it works](#how-it-works)
- [GPU engine](#gpu-engine)
- [Memory use and large files](#memory-use-and-large-files)
- [Comparison with turboSETI](#comparison-with-turboseti)
- [Performance](#performance)
- [Limitations](#limitations)
- [Tests](#tests)
- [Project layout](#project-layout)
- [License](#license)

## Features

- Taylor-tree de-Doppler search over positive and negative drift rates, with "drift blocks" for rates
  above one channel per time step.
- SIGPROC `.fil` (memory-mapped) and, with the `hdf5` feature, `.h5` files (pure Rust reader, no C library).
- 8-bit, 16-bit (unsigned integers) and 32-bit float samples.
- Multi-threaded CPU engine with bounded memory on files that have a coarse-channel structure.
- Optional CUDA engine, including a chunked mode for matrices larger than GPU memory.
- Optional turboSETI-compatible mode for directly comparable SNR values.
- ON/OFF cadence analysis of `.dat` files (`cadence` subcommand).

## Requirements

| Component | Needed for | Notes |
|---|---|---|
| Rust 1.85 or later | everything | the crate uses the 2024 edition; tested with 1.95 |
| NVIDIA GPU and driver | `gpu` feature | compute capability 7.5 or higher (kernels are compiled for `compute_75`) |
| CUDA Toolkit (NVRTC) | `gpu` feature | loaded at run time; tested with CUDA 13.3 and an RTX 4070 Ti |

Developed and tested on Windows 11. Other operating systems have not been tested.

## Build

```sh
git clone https://github.com/MaxIKweeger/turboSETI-rs.git
cd turboSETI-rs

cargo build --release                          # CPU, .fil only
cargo build --release --features hdf5          # CPU, .fil and .h5
cargo build --release --features gpu           # CPU and GPU, .fil only
cargo build --release --features "gpu hdf5"    # everything
```

The executable is `target/release/turboSETI-rs` (`target\release\turboSETI-rs.exe` on Windows).

| Cargo feature | Effect | Dependency |
|---|---|---|
| `gpu` | enables `--gpu` | `cudarc` |
| `hdf5` | enables reading `.h5` / `.hdf5` | `rust-hdf5` |

Always-on dependencies: `memmap2` and `rayon`.

## Usage

```
turboSETI-rs <file> [fscrunch=1] [snr=25] [max_drift_hz_s=1.0] [output.dat] [options]
```

### Positional arguments

| Argument | Default | Meaning |
|---|---|---|
| `file` | required | input file; `.h5`/`.hdf5` selects the HDF5 reader, anything else is read as SIGPROC |
| `fscrunch` | `1` | number of adjacent channels summed before the search (`1` = full resolution) |
| `snr` | `25` | detection threshold, in standard deviations of the noise |
| `max_drift_hz_s` | `1.0` | maximum drift rate searched, in both directions, in Hz/s |
| `output.dat` | see below | output path |

Arguments are positional: to choose the output path you must also give the three arguments before it.

The default output path is the input path with a trailing `.fil` removed, followed by `.dat`:
`obs.fil` gives `obs.dat`, whereas `obs.h5` gives `obs.h5.dat`. **An existing file is overwritten.**

### Options

| Option | Meaning |
|---|---|
| `--gpu` | run the search on the GPU (device 0); requires the `gpu` feature |
| `--compat-turboseti` | reproduce the choices of turboSETI 2.3.2 (see below) |
| `--pol=N` | index of the polarisation to analyse (default `0`) |
| `--tronquer` | ("truncate") if the number of time steps is not a power of two, analyse only the first `2^k` and print a warning, instead of failing |

### Environment variables

| Variable | Effect |
|---|---|
| `SETI_CANAUX_GROSSIERS=<n>` | CPU: number of coarse channels processed per window (default: about 1 GiB of data) |
| `SETI_GPU_MORCEAU=<columns>` | GPU: force chunked mode with chunks of this many columns |
| `SETI_PROFIL=1` | print timings of internal stages to standard error |

### Syntax examples

Linux/macOS-style paths are shown. In Windows PowerShell, replace `turboSETI-rs` with
`.\target\release\turboSETI-rs.exe`.

#### Basic runs

```sh
# all defaults: fscrunch 1, SNR >= 25, +/- 1 Hz/s, output voyager.dat
turboSETI-rs voyager.fil

# HDF5 input (hdf5 feature); the default output is voyager.h5.dat
turboSETI-rs voyager.h5

# build and run in one step, through cargo
cargo run --release --features "gpu hdf5" -- voyager.fil
```

#### Positional arguments

```sh
#            file         fscrunch  snr  max_drift  output
turboSETI-rs voyager.fil  1
turboSETI-rs voyager.fil  1         10
turboSETI-rs voyager.fil  1         10   4.0
turboSETI-rs voyager.fil  1         10   4.0        results/voyager.dat
```

The output directory must already exist.

#### Threshold, drift range and channel summing

```sh
# more sensitive (and more false positives)
turboSETI-rs obs.fil 1 15 1.0 obs_snr15.dat

# strong signals only
turboSETI-rs obs.fil 1 100 1.0 obs_snr100.dat

# wider drift range: +/- 4 Hz/s (more drift blocks, longer run)
turboSETI-rs obs.fil 1 25 4.0 obs_drift4.dat

# sum 4 adjacent channels before searching
turboSETI-rs obs.fil 4 25 4.0 obs_f4.dat
```

#### Options

Options start with `--` and can be placed anywhere on the command line.

```sh
# GPU
turboSETI-rs obs.fil --gpu
turboSETI-rs obs.h5 1 25 1.0 obs.dat --gpu

# turboSETI-compatible SNR and drift grid, CPU then GPU
turboSETI-rs obs.h5 1 25 1.0 compat_cpu.dat --compat-turboseti
turboSETI-rs obs.h5 1 25 1.0 compat_gpu.dat --compat-turboseti --gpu

# second polarisation of a multi-polarisation file
turboSETI-rs obs.fil 1 25 1.0 obs_pol1.dat --pol=1

# 20 time steps in the file: analyse the first 16
turboSETI-rs obs.fil 1 25 1.0 obs.dat --tronquer
```

#### Environment variables

```sh
# bash: smaller CPU windows (less memory)
SETI_CANAUX_GROSSIERS=4 turboSETI-rs obs.fil 1 25 1.0 obs.dat

# bash: print stage timings
SETI_PROFIL=1 turboSETI-rs obs.fil --gpu

# bash: force GPU chunked mode
SETI_GPU_MORCEAU=100000 turboSETI-rs obs.fil 1 25 1.0 obs.dat --gpu
```

```powershell
# PowerShell: set, run, then remove
$env:SETI_CANAUX_GROSSIERS = "4"
.\target\release\turboSETI-rs.exe obs.fil 1 25 1.0 obs.dat
Remove-Item Env:SETI_CANAUX_GROSSIERS
```

#### Timing a run

```powershell
# PowerShell
Measure-Command {
  .\target\release\turboSETI-rs.exe obs.h5 1 25 1.0 obs.dat --gpu | Out-Default
} | Select-Object TotalSeconds
```

```sh
# bash
time turboSETI-rs obs.h5 1 25 1.0 obs.dat --gpu
```

#### Processing several files

```sh
# bash
for f in data/*.fil; do turboSETI-rs "$f" 1 25 1.0 "${f%.fil}.dat" --gpu; done
```

```powershell
# PowerShell
Get-ChildItem data\*.fil | ForEach-Object {
  .\target\release\turboSETI-rs.exe $_.FullName 1 25 1.0 ($_.FullName -replace '\.fil$', '.dat') --gpu
}
```

### Example output

On the Voyager 1 test file (1,048,576 channels x 16 time steps):

```
1048576 canaux x 16 pas de temps, fscrunch 1 -> 2.794 Hz/canal
dérive max 1 Hz/s -> 7 bloc(s) par sens, pas de 0.0102 Hz/s
analyse complète en 189.7519ms : 3 candidat(s) >= 25 sigma
écrit : data\voyager.dat
     687.2 sigma  -0.3776 Hz/s  8419.297028 MHz  (canal 747929)
      87.3 sigma  -0.3980 Hz/s  8419.274374 MHz  (canal 756037)
      85.6 sigma  -0.3980 Hz/s  8419.319368 MHz  (canal 739933)
```

The lines mean: channels x time steps and channel width; maximum drift, number of drift blocks per
direction and drift-rate step; total search time and number of candidates; output file; then the five
strongest candidates (fewer here). The three above are the Voyager 1 carrier and its two sidebands.

## Input formats

### SIGPROC filterbank (`.fil`)

- Header between `HEADER_START` and `HEADER_END`, parsed following the
  [blimpy](https://github.com/UCBerkeleySETI/blimpy) implementation.
- Required keywords: `nbits`, `nchans`, `fch1`, `foff`, `tsamp`. An unknown keyword is an error.
- Data layout: for each time sample, `nifs` spectra of `nchans` little-endian values.
- The data size must be a whole number of time samples.

### HDF5 (`.h5`, `.hdf5`)

- Dataset `data` with shape (time, polarisation, channel).
- Attributes on that dataset: `fch1`, `foff`, `tsamp`, `tstart`, `nbits`; `source_name` is optional.
- Tested with the bitshuffle + LZ4 filter used by Breakthrough Listen.

### Constraints common to both

- `nbits` must be 8, 16 (read as unsigned integers) or 32 (float).
- The number of time steps must be a power of two, at least 2 (or use `--tronquer`).
- `nchans / fscrunch` must be larger than the number of time steps.
- One polarisation is analysed per run.

## Output format

A tab-separated `.dat` file with a commented header, following turboSETI's `file_writers.py`.
In default mode candidates are sorted by decreasing SNR. With `--compat-turboseti` they are written in
increasing channel order, as turboSETI does: the hit numbers matter to the
[cadence analysis](#onoff-cadence-analysis).

| Column | Content written by turboSETI-rs |
|---|---|
| `Top_Hit_#` | line number, starting at 1 |
| `Drift_Rate` | Hz/s |
| `SNR` | see [How it works](#how-it-works); depends on the mode |
| `Uncorrected_Frequency` | MHz, at the first time step |
| `Corrected_Frequency` | same value as the previous column |
| `Index` | channel index in the file |
| `freq_start`, `freq_end` | MHz, frequency span of the summed channels (identical when `fscrunch=1`) |
| `SEFD`, `SEFD_freq` | not computed: `0` |
| `Coarse_Channel_Number` | not computed: `0` |
| `Full_number_of_hits` | total number of candidates in the file |

`RA` and `DEC` are not read from the input and are written as `N/A`.

## ON/OFF cadence analysis

A signal coming from the observed star should appear when the telescope points at it (**ON**) and
disappear when it points elsewhere (**OFF**). The `cadence` subcommand applies this filter to a set of
`.dat` files. The method is the one of turboSETI's
[`find_event`](https://github.com/UCBerkeleySETI/turbo_seti/blob/master/turbo_seti/find_event/find_event.py),
re-implemented in Rust (see also [arXiv:1906.07750](https://arxiv.org/abs/1906.07750)).

```
turboSETI-rs cadence <on1.dat> <off1.dat> [on2.dat off2.dat ...] [options]
```

Files are given **in observation order**, ON and OFF alternating. They can be written by turboSETI-rs or
by turboSETI.

| Option | Default | Meaning |
|---|---|---|
| `--filtre=1\|2\|3` | `3` | filter level, see below |
| `--premier=ON\|OFF` | `ON` | type of the first file |
| `--snr=S` | none | keep hits with SNR strictly above `S` |
| `--derive-min=D` | none | keep hits with an absolute drift rate strictly above `D` Hz/s |
| `--derive-max=D` | none | keep hits with an absolute drift rate strictly below `D` Hz/s |
| `--derive-nulle` | off | also keep zero-drift hits |
| `--csv=FILE` | none | write the result as CSV, with turboSETI's columns; an existing file is overwritten |
| `--compat-turboseti` | off | reproduce turboSETI's behaviour |

| Level | An ON hit is kept if... |
|---|---|
| 1 | it passes the drift and SNR filters |
| 2 | in addition, **no** OFF hit lies within `file_max_drift x obs_length` of its frequency |
| 3 | in addition, it is found in **every** ON observation, at the predicted frequency `f + drift x delay`, within `\|drift\| x 2 x obs_length` |

A zero drift used to build a range is replaced by `DELTAF / DELTAT`, as in turboSETI.

### Examples

```sh
# 1. search each observation (here ABACAD-like: ON, OFF, ON, OFF, ON, OFF)
for f in cadence/*.h5; do turboSETI-rs "$f" 1 10 4.0 "${f%.h5}.dat" --compat-turboseti; done

# 2. events present in all ON observations and in no OFF observation
turboSETI-rs cadence cadence/*.dat --snr=10 --csv=events.csv

# level 2 only, cadence starting with an OFF observation
turboSETI-rs cadence off1.dat on1.dat off2.dat on2.dat --premier=OFF --filtre=2

# same result as turboSETI's find_event
turboSETI-rs cadence cadence/*.dat --snr=10 --compat-turboseti --csv=events_compat.csv
```

```powershell
# PowerShell: files sorted by name, which here is the observation order
$dats = (Get-ChildItem cadence\*.dat | Sort-Object Name).FullName
.\target\release\turboSETI-rs.exe cadence @dats --snr=10 --csv=events.csv
```

### Difference from turboSETI

At level 3, turboSETI removes duplicates using the hit number **inside its file**, which is not unique
across files, so it can drop rows. By default turboSETI-rs keeps every ON hit belonging to an event, once;
`--compat-turboseti` reproduces turboSETI's behaviour. On 600 random synthetic cadences, 317 produced
level-3 events and turboSETI omitted rows in 83 of them (105 rows).

By default turboSETI-rs also rejects files that are out of time order, have different `DELTAF` or
`DELTAT`, or whose ON observations name several sources.

Not supported: non-alternating ("complex") cadences, and splitting a long list into several cadences.

### Validation

**Random cadences.** On 2,000 random synthetic cadences (levels 1 to 3, all filters), the compatible mode
produced the same rows as turboSETI 2.3.2 `find_event`: 6,021 rows compared, no difference.

**Real cadence.** The six Voyager 1 observations of the
[turbo_seti tutorial](https://github.com/UCBerkeleySETI/turbo_seti/tree/master/tutorial) (about 288 MB;
see `tutorial/initialise.ipynb` there for the download links), `-M 4 -s 10`, compatible mode:

| Step | turboSETI 2.3.2 | turboSETI-rs, compatible mode |
|---|---|---|
| Search: 3 hits per ON file, none per OFF file | yes | same frequencies, drifts and SNR |
| Level 1 | 9 rows | 9 identical rows |
| Level 2 | 9 rows | 9 identical rows |
| Level 3 | 2 rows | 2 identical rows |

In default mode level 3 returns 6 rows: both signals in each of the three ON observations. Searching the six
files took 8.2 s with turboSETI-rs (CPU) and 46.9 s with turboSETI (one run).

## How it works

1. **Reading.** `.fil` files are memory-mapped and decoded value by value (the data offset is not
   necessarily aligned). HDF5 files are read in groups of time rows; the library parallelises the
   decompression.
2. **Coarse channels.** Their width is deduced from the header, assuming coarse channels of
   2.9296875 MHz (Green Bank Telescope / Breakthrough Listen):
   `nchans / round(bandwidth / 2.9296875 MHz)`. It is used only if it divides `nchans` exactly and holds
   at least 65,536 fine channels; otherwise the whole file is treated as one coarse channel.
3. **DC spike.** The centre channel of each coarse channel is replaced by the median of its neighbours
   (32 on each side).
4. **Taylor tree.** For every integer drift and every start channel, samples are summed along the
   corresponding line in `O(nt log nt n)` instead of `O(nt^2 n)`. A single tree covers up to one channel
   per time step.
5. **Drift blocks.** For larger drifts, row `t` is shifted by `b*t` channels before the tree, one block
   per `nt-1` channels of total drift (as in turboSETI's `populate_tree`). The drift-rate step is
   `channel_width / ((nt-1) * tsamp)`. In the default mode the number of blocks is rounded up, so the
   range covered can be slightly wider than requested.
6. **Negative drifts** are obtained by running the same computation on the reversed channel axis.
7. **Tiling.** On the CPU the search is split into tiles of up to 2,048 channels that fit in cache; shift,
   tree and thresholding are fused, and tiles are processed in parallel with `rayon`.
8. **Noise and SNR (default mode).** Median and MAD (scaled by 1.4826), common to all drift rates,
   estimated per coarse channel on about 32 regularly spaced tiles.
   `SNR = (sum - median) / (1.4826 * MAD)`.
9. **Pruning.** The best drift is kept for each channel. A detection is then discarded if another one
   within twice the maximum drift (in channels) has a strictly higher SNR, as in turboSETI's
   `tophitsearch`.

The last `nt` channels of the search domain are ignored (edge effect).

## GPU engine

```sh
cargo build --release --features gpu
turboSETI-rs observation.fil 1 25 1.0 observation.dat --gpu
```

CUDA kernels are compiled at run time with NVRTC and the resulting PTX is cached in the system temporary
directory.

| Kernel path | When | Description |
|---|---|---|
| fused | up to 64 time steps | one kernel loads a tile of columns into shared memory and performs shift, all tree stages, then noise sampling or thresholding; only the input matrix occupies GPU memory |
| staged | more than 64 time steps | one kernel per tree stage in global memory; three matrices are held on the GPU |

If the matrix (or three matrices on the staged path) does not fit in free GPU memory, the engine switches
automatically to **chunked mode**: the file is processed in column chunks, with the overlap required by
the shift and the tree, and each chunk is read from disk and sent to the GPU as needed.

At most 8 Mi (8,388,608) raw candidates per drift block are supported; beyond that turboSETI-rs stops with
an error (threshold too low or massive interference).

Automated tests compare GPU and CPU results on the fused, staged and chunked paths. The automatic switch
to chunked mode has not been exercised on real data larger than GPU memory, and the staged path has not
been benchmarked on large files.

## Memory use and large files

On the CPU, a file with a coarse-channel structure is processed in windows of about 1 GiB (at least one
coarse channel, plus the required overlap). Raw candidates are merged and pruned globally, so the results
are **identical** to a single-pass run (covered by a test with signals crossing window boundaries).
Without that structure the file is processed in one piece and memory use is proportional to its size.

Measurements on a real 4 GiB GBT file (67 M channels x 16 time steps; Windows, 64 GB RAM, one run each):

| Configuration | Time | Private memory (peak) | Working set (peak) |
|---|---|---|---|
| turboSETI-rs CPU, default windows | 7.4 s | 2.1 GiB | 6.1 GiB |
| turboSETI-rs CPU, `SETI_CANAUX_GROSSIERS=4` | 7.7 s | 0.5 GiB | 4.5 GiB |
| turboSETI-rs GPU | 3.2 s | 4.8 GiB (includes GPU memory) | 4.5 GiB |
| turboSETI-rs CPU, `.h5` | 11.6 s | 1.2 GiB | 1.2 GiB |
| turboSETI-rs GPU, `.h5` | 5.6 s | 4.6 GiB | 0.4 GiB |
| turboSETI 2.3.2 CPU (64 coarse channels, converted `.h5`) | 73 s | 3.0 GiB | 1.7 GiB |
| turboSETI 2.3.2 GPU (CuPy) | 61 s | not re-measured | 1.8 GiB |

The working set includes pages of the memory-mapped file, which the system can reclaim. Smaller windows
save memory but add a fixed cost per window and per drift block: on a 504 MiB file with 2 time steps, the
run took 3.5 s with one window, 6.7 s with windows of 4 coarse channels and 12.7 s with 1.

## Comparison with turboSETI

With `--compat-turboseti`, turboSETI-rs follows the choices of turboSETI 2.3.2:

| Choice | turboSETI-rs, default mode | turboSETI-rs, compatible mode (as turboSETI) |
|---|---|---|
| Noise estimate | median / MAD of sampled tiles | median and standard deviation (values between the 5th and 95th percentiles) of the time-summed spectrum, per coarse channel |
| Zero drift | searched | excluded |
| DC spike | median of neighbours | mean of the two adjacent channels |
| Drift blocks per direction | enough to cover the requested rate | `floor(max_drift / (channel_width * tsamp)) + 1`, slightly below the requested rate (0.946 Hz/s for 1 Hz/s on HIP56445) |
| Pruning | over the whole band | within each coarse channel |
| Ties | | broken as turboSETI does |

**SNR values of turboSETI-rs in default mode are not comparable with turboSETI's.** Use the compatible mode to compare.

Observed agreement between turboSETI-rs (compatible mode) and turboSETI (`-M 1 -s 25`):

| File | turboSETI-rs compared with turboSETI |
|---|---|
| Voyager 1 | 3 of 3 candidates identical (frequency, drift, SNR within 0.1 %) |
| Synthetic file | 2 of 2 identical |
| Real 4 GiB GBT file | 31 of 32 identical; the last differs by one drift step on an exact SNR tie at a DC spike |
| HIP56445, 14.2 GiB HDF5 | all 12,281 turboSETI candidates found (frequency, drift, SNR within 0.2 %); turboSETI-rs reports 4 more (probable cause, unverified: coarse-channel edges) |

## Performance

All figures come from one Windows machine with an NVIDIA RTX 4070 Ti. They are not a general benchmark.

### Small files (whole process, 3 runs), +/- 1 Hz/s

| File | turboSETI-rs (Rust), CPU | turboSETI 2.3.2 (Python), CPU |
|---|---|---|
| Voyager 1, 64 MiB (16 x 1,048,576) | 0.24 s | 5.4 s (2.6 s of which is Python start-up) |
| Synthetic, 256 MiB (64 x 1,048,576) | 1.3 s | 11.7 s (same) |

### turboSETI-rs alone: CPU and GPU (full analysis, including 0.12 to 0.19 s of GPU initialisation, 3 runs)

| File | turboSETI-rs CPU | turboSETI-rs GPU |
|---|---|---|
| Voyager 1, 64 MiB (16 time steps) | 0.20 s | 0.19 s |
| Synthetic, 256 MiB (64 time steps) | 1.15 s | 0.35 s |
| Real GBT, 504 MiB (66 M channels, 2 time steps) | 3.45 s | 1.45 s |

On the 504 MiB file turboSETI could not be compared: blimpy rejects the file.

### HIP56445 (Breakthrough Listen, GBT, L band)

14.2 GiB HDF5 file, 318,230,528 channels x 16 time steps (308 coarse channels of 1,033,216 channels),
`-M 1 -s 25`, one run each, whole-process time (Python start-up included for turboSETI):

| Engine | turboSETI-rs (Rust), compatible mode | turboSETI 2.3.2 (Python) | turboSETI-rs is faster by |
|---|---|---|---|
| CPU | 69.2 s | 1,291.5 s | 18.7x |
| GPU | 58.7 s | 1,187.1 s | 20.2x |
In default mode turboSETI-rs took 57.0 s on the CPU and 39.3 s on the GPU and found 23,721 candidates (identical
on both). A later GPU run in default mode took 44.6 s, with the same number of candidates.

Most candidates on this file are radio-frequency interference. No astronomical interpretation is made
here.

## Limitations

- Prototype, validated on few real files. The real files tested have 2 or 16 time steps for the large
  ones; no file with both many time steps and many channels has been tested.
- RA, DEC, SEFD and the coarse-channel number are not provided in the output.
- The number of time steps must be a power of two (`--tronquer` ignores the extra ones).
- One polarisation per run; 8-bit and 16-bit integers are assumed unsigned.
- The coarse-channel detection assumes the GBT / Breakthrough Listen channelisation. For other
  instruments the file is treated as a single coarse channel.
- Many 8-bit GBT products have very wide channels (for example 366 kHz) and are not suited to a
  narrowband search.
- In default mode, a threshold that is too low (around 15) already produces false positives from the tail
  of the noise distribution; stay near 25 or above.
- HDF5 reading has not been tested with other filters, corrupted files or multi-polarisation files.
- Only the first CUDA device is used.

## Tests

```sh
cargo test --release                          # 41 tests
cargo test --release --features "gpu hdf5"    # 44 tests (requires a CUDA GPU)
```

- **Unit tests:** header parser, Taylor tree against direct summation for all drifts and channels, tiled
  against global search, turboSETI noise statistics, pruning, coarse-channel width from real headers,
  `.dat` format, cadence filter levels and boundaries.
- **Integration tests** (`tests/integration.rs`): generated `.fil` files with injected signals (opposite
  drifts, more than one channel per step, noise only, close signals, invalid files, 8/16-bit data,
  polarisations, time truncation), GPU against CPU, windowed against single-pass processing.
- **Cadence comparison:** `tests/compare_find_event.py` compares the cadence analysis with turboSETI on
  300 random cadences. `cargo test` runs it when a `venv/` containing `turbo_seti` exists in the project
  directory.
- Some tests use real files expected in `data/` (not versioned). They are skipped, and reported as
  passed, when those files are absent.

## Project layout

| Path | Content |
|---|---|
| `src/bin/turboSETI-rs.rs` | command-line interface |
| `src/header.rs` | SIGPROC header parser |
| `src/filterbank.rs` | `.fil` and `.h5` readers |
| `src/dedoppler.rs` | Taylor tree, tiling, noise statistics |
| `src/search.rs` | search orchestration, windows, pruning |
| `src/gpu.rs` | CUDA engine and kernels |
| `src/dat.rs` | `.dat` writer |
| `src/cadence.rs` | `.dat` reader and ON/OFF analysis |
| `tests/integration.rs` | integration tests |
| `tests/compare_find_event.py` | comparison with turboSETI `find_event` |

## License

Released under the [MIT License](LICENSE), Copyright (c) 2026 MaxIKweeger. You may use, modify and
redistribute this software, provided that the copyright notice and the license text are kept in all copies
or substantial portions of it.

If you use turboSETI-rs in your work, a mention of the project and a link to
https://github.com/MaxIKweeger/turboSETI-rs are appreciated (a request, not a condition of the license).
