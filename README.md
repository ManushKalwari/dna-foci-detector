# DNA Foci Detector

Napari application for segmenting nuclei and detecting, counting, and measuring
fluorescent foci in 3D CZI and LSM microscopy images.

## Features

- Batch processing for CZI and LSM stacks
- Cellpose nucleus segmentation with `cyto3` or `nuclei`
- Multiscale 3D Difference-of-Gaussians focus detection
- Native-resolution 3D watershed measurements
- Physical dimensions from image metadata
- Manual voxel-size prompt when metadata is unavailable
- Cleaned stain views with spot and nuclear boundary overlays, plus a calibrated 3D preview
- Per-nucleus counts and per-focus CSV output

Source images are never modified.

## Method

1. Cellpose segments nuclei in 3D or by linked XY slices. A local refinement
   checks touching labels with a persistent concave interface and axially
   separated interiors. It moves the shared boundary only when the nuclear
   stain shows a stronger edge there.
2. A multiscale 3D Difference-of-Gaussians detector finds local maxima inside
   the nuclear masks. Each focus belongs to the 3D label at its peak.
3. Weak candidates and repeated peaks across adjacent Z planes are removed.
4. A marker-controlled local half-prominence watershed measures each retained
   focus on the native-resolution foci channel.

Reported dimensions are apparent fluorescence extents. They are not
PSF-corrected biological dimensions.

## Installation

Python 3.11 and Windows PowerShell are required.

```powershell
git clone https://github.com/ManushKalwari/dna-foci-detector.git
Set-Location dna-foci-detector
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r .\foci_detector\requirements.txt
.\foci_detector\setup_segmentation.ps1
```

Cellpose runs in a separate CPU environment to keep its dependency versions
isolated from Napari.

## Run

```powershell
.\.venv\Scripts\python.exe .\foci_detector\app.py
```

Use **Open** on the bottom bar or drop CZI or LSM files into the window.
Inspect the stains in the left rail and choose the nuclear, primary foci,
and optional secondary foci channels for each image in **Detection settings**.
Use the round **Run detection** button to start. Click **Review channels**
after a run to revisit the channel choices. The default minimum spot volume
is `0.2 µm³`. Setting it to zero disables volume filtering.

The Obsidian shell uses Napari 0.6.6 and PySide6/Qt 6.8.3. If the bottom bar
flickers or clips over the image on Windows, launch it as an owned tool window.

```powershell
$env:DNA_FOCI_FLOATING_BAR = 'tool'
.\.venv\Scripts\python.exe .\foci_detector\app.py
```

## Output

The application saves two files beside the first selected image:

- `spot_counts_all_images.csv`: one row per segmented nucleus, including zero
  counts
- `focus_measurements_all_images.csv`: one row per counted focus

The measurement file contains:

| Column | Description |
| --- | --- |
| `source_image` | Source filename |
| `focus_id` | Spot number within the nucleus |
| `nucleus_id` | Nuclear label |
| `width_x_um` | Watershed extent along X |
| `width_y_um` | Watershed extent along Y |
| `depth_z_um` | Watershed extent along Z |
| `volume_um3` | Calibrated watershed volume |

Missing measurements remain blank. Review the nuclear masks and Batch report
before analysis.

### Size bins and spatial analysis

Enter comma-separated increasing watershed-volume cutoffs in µm³. For example,
`0.05, 0.10` creates bins ≤0.05, (0.05, 0.10], and >0.10. The bin counts use
all detected candidates with measured volumes. The minimum-volume control
still governs the regular count, focus measurements, and spatial results.

Envelope proximity measures the 3D distance from a focus center to its
segmented nuclear boundary on the processing grid. Missing distances are left blank.

To compare stains, select a secondary foci channel and rerun detection.
Confirm the channel indices against the acquisition. Both channels share
the same detection settings. Colocalization pairs spots one-to-one within
each nucleus at or below the 3D center-distance cutoff. The channels are
assumed to be registered.

Export also writes `foci_size_bin_counts_all_images.csv`,
`focus_spatial_analysis_all_images.csv`, and
`focus_colocalization_all_images.csv`.

Enable **Measure nucleolus proximity (Channel 2)** before running detection to
segment dark regions inside the existing nuclear masks at native 3D resolution.
Review the **Nucleolus boundaries** layer across Z slices. **Export CSV** adds
`focus_nucleolus_proximity_all_images.csv` with one row per counted focus, its
distance to the nearest putative nucleolus in the same nucleus, and whether the
distance is at or below the cutoff. A focus inside a region has distance zero.
Changing the cutoff updates the next export using the cached distances.

## Tests

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s .\foci_detector\tests -v
```

## macOS Apple Silicon build

The `Build macOS Apple Silicon` GitHub Actions workflow creates an ad-hoc signed,
self-contained application for Apple Silicon Macs. The artifact includes the
Napari viewer, CPU Cellpose runtime, and both supported Cellpose models. Python
is not required on the destination Mac.

The build is not notarized. Follow `READ_ME_FIRST.txt` in the artifact for the
first launch.
