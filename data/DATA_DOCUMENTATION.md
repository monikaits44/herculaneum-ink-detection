# Herculaneum Scroll Data — Comprehensive Documentation

## Table of Contents

1. [Overview](#1-overview)
2. [Data Source & Access](#2-data-source--access)
3. [Quick-Access Symlink Map](#3-quick-access-symlink-map)
4. [Scroll 1 — PHercParis4 (Training Data)](#4-scroll-1--phercparis4-training-data)
5. [Scroll 5 — PHerc172 (Test Data)](#5-scroll-5--pherc172-test-data)
6. [The .volpkg Format](#6-the-volpkg-format)
7. [Volume Data (CT Scans)](#7-volume-data-ct-scans)
8. [Segments (Paths) & Z-Layers](#8-segments-paths--z-layers)
9. [Volume Grids (3D TIFF Cubes)](#9-volume-grids-3d-tiff-cubes)
10. [OME-Zarr Standardized Format](#10-ome-zarr-standardized-format)
11. [ThaumatoAnakalyptor Outputs](#11-thaumatoanakalyptor-outputs)
12. [Volumetric Instance Labels (Scroll 1 Only)](#12-volumetric-instance-labels-scroll-1-only)
13. [Auxiliary Data](#13-auxiliary-data)
14. [Data Sizes & Storage Notes](#14-data-sizes--storage-notes)
15. [Z-Layer Relevance for Ink Detection](#15-z-layer-relevance-for-ink-detection)
16. [Key Segment IDs for Experiments](#16-key-segment-ids-for-experiments)
17. [Data Pipeline: From CT Scan to Ink](#17-data-pipeline-from-ct-scan-to-ink)
18. [Known Gaps & Missing Data](#18-known-gaps--missing-data)

---

## 1. Overview

This dataset comes from the **Vesuvius Challenge** (https://scrollprize.org/), a machine learning competition to virtually read Herculaneum papyrus scrolls carbonized by the eruption of Mount Vesuvius in 79 AD.

We have **two scrolls** available:

| Property | Scroll 1 (Training) | Scroll 5 (Test) |
|---|---|---|
| **Name** | PHercParis4 | P.Herc. 172 (PHerc172) |
| **Role** | Training data | Test / evaluation data |
| **Volume package** | `PHercParis4.volpkg` | `PHerc172.volpkg` |
| **Number of CT scans** | 2 (Scan A + Scan B) — ⚠️ RAW SLICES NOT ON DISK | 1 — ⚠️ RAW SLICES NOT ON DISK |
| **Number of segments** | 178 (partial download; was 284) | 23 (partial download; was 25) |
| **Voxel resolution** | 7.91 µm | 7.91 µm |
| **Energy** | 54 keV | 53 keV |
| **Layer data** | ✅ 176/178 segments have 65 TIF layers | ✅ All 23 segments have 65 JPG layers |

---

## 2. Data Source & Access

### Raw Data Location (Read-Only, Shared)
```
/home/atuin/b292dc/b292dc10/Herculaneum/
├── Scroll1/
│   └── PHercParis4.volpkg/
└── Scroll5/
    └── PHerc172.volpkg/
```

### Workspace Symlink Location (Your Working Copy)
```
/home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection/data/
```

> **IMPORTANT**: The raw data is read-only and shared among users. All experiment outputs should go into your workspace, never write to the source directory.

> **⚠️ DOWNLOAD ISSUES (as of April 2026)**: The cluster is experiencing issues downloading the full Scroll 1 and Scroll 5 data. Many directories are missing (volumes/, volumes_zarr/, volumes_masked/, etc.). Use the **`vesuvius` Python library** (`pip install vesuvius`, https://pypi.org/project/vesuvius/) to stream missing data on-demand.

> **STORAGE POLICY**: Do NOT use `/home/atuin` to store your data — that space is reserved for scroll data. Use `/home/hpc` or `/home/vault` instead. See https://doc.nhr.fau.de/data/filesystems/

---

## 3. Quick-Access Symlink Map

All symlinks live under `data/` and point into the shared storage. Use these for day-to-day access:

### Scroll 1 (Training)
| Symlink | Target | Status | Description |
|---|---|---|---|
| `data/scroll1/volpkg` | Full volpkg folder | ✅ | Root of all Scroll 1 data |
| `data/scroll1/segments` | `paths/` | ✅ | 178 segments (partial; originally 284) |
| `data/scroll1/volume_grids` | `volume_grids/` | ⚠️ | Only 11+10 cubes present (of ~7,889) |
| `data/scroll1/thaumato_outputs` | `thaumato_outputs/` | ✅ | ThaumatoAnakalyptor segmentation results |
| `data/scroll1/instance_labels` | `volumetric-instance-labels/` | ✅ | Manual instance segmentation labels (unpacked) |
| `data/scroll1/umbilici` | `umbilici/` | ✅ | Scroll center axis coordinates |

**Removed (broken — source data not yet downloaded):**
- ~~`data/scroll1/volume_scan_A`~~ → `volumes/` directory does not exist on cluster
- ~~`data/scroll1/volume_scan_B`~~ → same
- ~~`data/scroll1/volumes_zarr`~~ → `volumes_zarr_standardized/` not on cluster
- ~~`data/scroll1/volumes_masked`~~ → `volumes_masked/` not on cluster

→ **Use `vesuvius` Python library** to stream this missing volume data (see Section 18).

### Scroll 5 (Test)
| Symlink | Target | Status | Description |
|---|---|---|---|
| `data/scroll5/volpkg` | Full volpkg folder | ✅ | Root of all Scroll 5 data |
| `data/scroll5/segments` | `paths/` | ✅ | 23 segments (was 25) |
| `data/scroll5/thaumato_outputs` | `thaumato_outputs/` | ✅ | ThaumatoAnakalyptor outputs |
| `data/scroll5/normal_grids` | `normal_grids/` | ✅ | Surface normal grids |
| `data/scroll5/representations` | `representations/` | ✅ | Direction fields and predictions |

**Removed (broken — source data not yet downloaded):**
- ~~`data/scroll5/volume_scan`~~ → `volumes/` directory does not exist on cluster
- ~~`data/scroll5/volume_grids`~~ → not on cluster
- ~~`data/scroll5/volumes_zarr`~~ → not on cluster
- ~~`data/scroll5/volumes_zarr_standardized`~~ → not on cluster

→ **Use `vesuvius` Python library** to stream this missing volume data (see Section 18).

### Top-Level Shortcut
| Symlink | Target | Description |
|---|---|---|
| `data/Herculaneum_raw` | `/home/atuin/b292dc/b292dc10/Herculaneum` | Full raw dataset |

---

## 4. Scroll 1 — PHercParis4 (Training Data)

### Full Directory Tree
```
Scroll1/PHercParis4.volpkg/
├── config.json                          # {"materialthickness":150.0, "name":"PHercParis4", "version":7}
├── [MISSING] volumes/                   # ⚠️ NOT ON CLUSTER — raw CT scan slices not yet downloaded
│                                        #   Use `vesuvius` Python library to stream volume data
├── paths/                               # 178 segments (partial; originally 284, up to 20230711)
│   ├── 20230503225234/                  # Example segment
│   │   ├── <id>.obj                     #   3D mesh of the papyrus surface
│   │   ├── <id>.ppm                     #   Per-Pixel Map: maps 2D→3D coordinates
│   │   ├── <id>_mask.png               #   Valid-area mask for this segment
│   │   ├── <id>.tif                     #   Surface texture rendering
│   │   ├── <id>_cellmap.tif            #   Cell membership map
│   │   ├── layers/                      #   ✅ Z-layer TIFs (65 layers, 00.tif–64.tif) — NOW AVAILABLE
│   │   ├── meta.json                    #   {"type":"seg", "volume":"20230205180739", ...}
│   │   ├── pointset.vcps               #   Volume Cartographer point set
│   │   ├── area_cm2.txt                #   Physical area of segment in cm²
│   │   └── author.txt                  #   Segmenter attribution
│   ├── [MISSING] 20231231235900_GP/     # ⚠️ Grand Prize segment NOT on cluster (was in full download)
│   └── ... (176 more segments, range: 20230503–20230711)
├── volume_grids/                        # 3D TIFF cubes — ⚠️ PARTIALLY DOWNLOADED
│   ├── 20230205180739/                  #   Only 11 cubes present (of ~7,889)
│   │   └── cell_yxz_001_001_001..011    #   ~239 MB per cube
│   └── 20230206171837/                  #   Only 10 cubes present
├── [MISSING] volumes_zarr_standardized/ # ⚠️ NOT ON CLUSTER
├── [MISSING] volumes_masked/            # ⚠️ NOT ON CLUSTER
├── thaumato_outputs/                    # ThaumatoAnakalyptor autosegmentation
│   ├── scroll1_autosegmentation_20240821000000/   # 43 working mesh windows + predictions
│   └── scroll1_autosegmentation_20241003234631/
├── volumetric-instance-labels/          # Manual annotation data
│   ├── instance-labels/                 #   256³ NRRD cubes with per-sheet instance IDs
│   ├── instance-labels-harmonized/      #   Cross-boundary harmonized IDs (RECOMMENDED)
│   ├── instance-labels-harmonized.zip   #   Easy-download archive (1.47 GB)
│   ├── semantic-labels/                 #   Foreground/background U-Net masks
│   └── README.txt
├── umbilici/
│   └── umbilicus-scroll1a_zyx.txt       # Scroll center axis coordinates (Z,Y,X per line)
├── transforms/                          # Coordinate-system transforms between scans
├── renders/                             # Volume Cartographer render intermediates
└── working/
    ├── output.webm                      # Visualization video
    └── Scroll1_part_1_54keV_3.24um.mp4  # High-res video (1.84 GB)
```

### Scan A Metadata (`volumes/20230205180739/meta.json`)
```json
{
  "height": 7888,
  "width": 8096,
  "slices": 14376,
  "voxelsize": 7.91,
  "min": 0.0,
  "max": 65535.0,
  "type": "vol",
  "uuid": "20230205180739",
  "name": "PHercParis4 54keV stitched_part_1, cropped 8096x7888+1184+1040"
}
```
- **Resolution**: 8096 × 7888 pixels per slice
- **Depth**: 14,376 slices along the Z axis
- **Data type**: uint16 (0–65535)
- **Voxel size**: 7.91 µm isotropic
- **Per-slice file size**: ~122 MB (uncompressed TIFF)
- **Total raw volume**: ~1.7 TB for Scan A alone

---

## 5. Scroll 5 — PHerc172 (Test Data)

### Full Directory Tree
```
Scroll5/PHerc172.volpkg/
├── config.json                          # {"materialthickness":150.0, "name":"P.Herc. 172", "version":7}
├── README.txt                           # Data description
├── [MISSING] volumes/                   # ⚠️ NOT ON CLUSTER — use `vesuvius` library to stream
├── paths/                               # 23 segments (was 25)
│   ├── 20241025062040/                  # Example segment
│   │   ├── <id>_flat.obj               #   Flattened 3D mesh (151 MB)
│   │   ├── <id>_flat_0.png             #   Flattened surface image
│   │   ├── <id>_flat_mask.png          #   Flat mask
│   │   ├── <id>_prediction_rotated_0_layer_17.png   # Ink prediction at layer 17
│   │   ├── composite.jpg               #   Composite visualization
│   │   ├── layers/                      #   ✅ Z-layer JPGs (65 layers, 00.jpg–64.jpg) — NOW AVAILABLE
│   │   ├── pointset.vcps               #   Volume Cartographer point set
│   │   ├── pointset.vcano              #   Vcano format point set (882 MB)
│   │   └── meta.json                    #   {"type":"seg", "volume":"20241024131838"}
│   └── ... (22 more segments)
├── [MISSING] volume_grids/              # ⚠️ NOT ON CLUSTER
├── [MISSING] volumes_zarr/              # ⚠️ NOT ON CLUSTER
├── [MISSING] volumes_zarr_standardized/ # ⚠️ NOT ON CLUSTER
├── normal_grids/                        # Surface normal vectors per grid cell
│   ├── metadata.json                    #   {"grid-step":64, "sparse-volume":4, "spiral-step":20.0}
│   ├── xy/ & xy_img/                    #   XY plane normal grids + images
│   ├── xz/ & xz_img/                   #   XZ plane normal grids + images
│   └── yz/ & yz_img/                    #   YZ plane normal grids + images
├── representations/
│   ├── direction_fields/                #   Vector field representations
│   └── predictions/                     #   ML predictions
├── thaumato_outputs/
│   ├── scroll5_thaumato_jan15/          #   January 2025 segmentation run
│   └── scroll5_thaumato_nov1/           #   November 2024 segmentation run
├── transforms/                          #   Scan-to-scan transforms
│   └── README.txt
└── working/
    ├── PHerc172_53keV_7.91um/           #   Cross-section slices
    │   ├── *_xz_slice_03349.png         #     XZ cross-section (141 MB)
    │   └── *_yz_slice_04549.png         #     YZ cross-section (102 MB)
    ├── PHerc172_initial_ThaumatoAnakalyptor_output.jpg   # Initial output
    ├── scroll5_pointcloud_parts/        #   Point cloud data
    └── wrap_labels.json                 #   Wrap labeling data
```

### Volume Metadata (`volumes/20241024131838/meta.json`)
```json
{
  "height": 6700,
  "width": 9100,
  "slices": 21000,
  "voxelsize": 7.91,
  "min": 0.0,
  "max": 65535.0,
  "type": "vol",
  "uuid": "20241024131838",
  "name": "P.Herc. 172, 53keV, 7.91um"
}
```
- **Resolution**: 9100 × 6700 pixels per slice
- **Depth**: 21,000 slices along the Z axis
- **Data type**: uint16 (0–65535)
- **Voxel size**: 7.91 µm isotropic
- **Per-slice file size**: ~117 MB

---

## 6. The .volpkg Format

A `.volpkg` (Volume Package) is the standard data container defined by the **Volume Cartographer** software project. It organizes all data related to a single scroll:

```
<scroll_name>.volpkg/
├── config.json      → Global parameters (material thickness, version)
├── volumes/         → Raw CT scan data (the source of truth)
├── paths/           → Segmentation results (virtual unwrapping surfaces)
├── volume_grids/    → Alternative 3D access format (TIFF cubes)
├── renders/         → Intermediate rendering outputs
├── transforms/      → Coordinate transforms between scans
└── working/         → Miscellaneous auxiliary files
```

### config.json Fields
| Field | Meaning |
|---|---|
| `name` | Human-readable scroll name |
| `materialthickness` | Estimated papyrus thickness in µm (150.0) |
| `version` | Format version number (7) |

The `materialthickness` of 150.0 µm is critical for Z-layer analysis: it defines how many voxels span the thickness of a single papyrus sheet. At 7.91 µm/voxel, that's approximately **19 voxels** through the papyrus.

---

## 7. Volume Data (CT Scans)

### What Are the Volume Slices?

Each volume consists of hundreds to thousands of **2D TIFF images** stacked along the Z axis, collectively forming a 3D volumetric representation of the scroll as captured by an X-ray CT scanner.

| Property | Scroll 1 Scan A | Scroll 1 Scan B | Scroll 5 |
|---|---|---|---|
| **UUID** | 20230205180739 | 20230206171837 | 20241024131838 |
| **Width (X)** | 8,096 px | — | 9,100 px |
| **Height (Y)** | 7,888 px | — | 6,700 px |
| **Slices (Z)** | 14,376 | 7,879 | 21,000 |
| **Voxel size** | 7.91 µm | 7.91 µm | 7.91 µm |
| **Bit depth** | uint16 | uint16 | uint16 |
| **Slice size** | ~122 MB | — | ~117 MB |
| **File names** | 00000.tif – 14375.tif | 00000.tif – 07878.tif | 00000.tif – 20999.tif |

### Understanding Coordinate Axes
- **X axis**: Horizontal within a slice (width direction)
- **Y axis**: Vertical within a slice (height direction)
- **Z axis**: Stack/depth direction — this is perpendicular to the slices
  - Z = 0 at the **bottom** of the scan, increasing upward
  - Each slice increment represents 7.91 µm of physical depth

### Two Scans for Scroll 1?
Scroll 1 was scanned in two halves:
- **Scan A** (20230205180739): 14,376 slices — the full/main scan
- **Scan B** (20230206171837): 7,879 slices — covers a portion of the scroll

The `transforms/` directory would normally contain the alignment matrix between these two scans. Most ink detection work uses **Scan A** as the primary reference.

---

## 8. Segments (Paths) & Z-Layers

### What Is a Segment?

A "segment" (stored under `paths/`) represents a **virtual unwrapping surface** — a sheet of papyrus that has been computationally identified and flattened within the 3D volume. Each segment was produced by Volume Cartographer or ThaumatoAnakalyptor.

### Segment Contents

| File | Purpose |
|---|---|
| `<id>.obj` | 3D triangular mesh of the papyrus surface in volume coordinates |
| `<id>.ppm` | **Per-Pixel Map** — maps each pixel in the 2D flattened view back to its 3D (X,Y,Z) position in the volume |
| `<id>_mask.png` | Binary mask indicating which pixels in the flat view are valid |
| `<id>.tif` | Rendered surface texture (mean of nearby voxels) |
| `<id>_cellmap.tif` | Map of which grid cell each surface point belongs to |
| `pointset.vcps` | Volume Cartographer point set (3D surface points) |
| `pointset.vcano` | Vcano format surface annotations (Scroll 5 only, newer format) |
| `meta.json` | Segment metadata (type, associated volume UUID, etc.) |
| `area_cm2.txt` | Physical area of the segment surface in cm² |
| `author.txt` | Attribution of who created this segment |
| `layers/` | **Z-layer images** — the critical data for ink detection |

### Z-Layers: The Key to Ink Detection

The `layers/` directory is the **most important data** for this project. Each layer file represents a 2D image sampled from the 3D volume at a specific **depth offset** from the segmented surface:

```
# Scroll 1 layers (TIF format):
layers/
├── 00.tif    ← Deepest layer below the surface (furthest into the scroll)
├── 01.tif
├── ...
├── 32.tif    ← Approximate center = the segmented surface itself
├── ...
├── 63.tif
└── 64.tif    ← Shallowest layer above the surface (nearest to observer)

# Scroll 5 layers (JPG format):
layers/
├── 00.jpg ... 64.jpg   ← Same structure but JPEG format
```

**Key Facts:**
- Typically **65 layers** (00.tif – 64.tif) per segment
- Layer numbering runs from one side of the papyrus through to the other
- The **center layer** (~32) corresponds to the segmentation surface
- Each layer is offset by **1 voxel = 7.91 µm** from its neighbors in the surface-normal direction
- All 65 layers span approximately **514 µm** (65 × 7.91 µm), which is about **3.4× the papyrus thickness**
- Image dimensions match the segment's 2D flattened dimensions

> **✅ CURRENT STATUS (April 2026)**: Z-layer files are now available on disk for most segments.
> - **Scroll 1**: 176 of 178 segments have 65 layers each (format: `.tif`)
> - **Scroll 5**: All 23 segments have 65 layers each (format: `.jpg` — note: JPEG, not TIFF)
>
> **⚠️ FORMAT DIFFERENCE**: Scroll 1 layers are `.tif` (lossless), Scroll 5 layers are `.jpg` (lossy). Account for this in any cross-scroll comparison or intensity analysis.

### Why Z-Layers Matter for Ink Detection

Ink was applied to the **surface** of the papyrus. After carbonization, the ink (carbon-based, often with trace metals) has a subtly different X-ray absorption than the surrounding carbonized papyrus. By sampling multiple Z-layers across the surface, we can:

1. **Locate the ink signal**: Ink sits on or just under the true surface
2. **Build a depth profile**: Compare voxel intensities across layers
3. **Train ML models**: Feed multi-layer stacks to neural networks that learn to distinguish ink from non-ink regions
4. **Reduce false positives**: Structural features (cracks, voids) appear differently across depth than ink does

### The PPM (Per-Pixel Map) File

The `.ppm` file is a binary mapping that connects each 2D pixel in the flattened view to its 3D coordinates in the volume. This is how Z-layers are generated:

1. For each pixel in the segment's 2D view, look up its 3D position (X, Y, Z) from the PPM
2. Compute the surface normal at that point
3. Sample the 3D volume at Z-offsets along the normal: Z-32, Z-31, ..., Z, ..., Z+31, Z+32
4. Write each offset's sampled values into the corresponding layer image

---

## 9. Volume Grids (3D TIFF Cubes)

An alternative to the slice-based volume format. Instead of 2D slices, the entire volume is tiled into **3D TIFF cubes** of 500×500×500 voxels:

```
volume_grids/20230205180739/
├── cell_yxz_001_001_001.tif    # Cube at grid position (Y=1, X=1, Z=1)
├── cell_yxz_001_001_002.tif    # Next cube along Z
├── ...
└── cell_yxz_016_017_029.tif    # Last cube
```

- **Naming**: `cell_yxz_YYY_XXX_ZZZ.tif` where YYY/XXX/ZZZ are 1-indexed grid positions
- **Scroll 1 Scan A**: Originally 7,889 cube files, ~239 MB each — ⚠️ **only 11 cubes present** on cluster (cell_yxz_001_001_001 through _011)
- **Scroll 1 Scan B**: Only 10 cubes present
- **Scroll 5**: ⚠️ **volume_grids/ directory not on cluster**
- **Advantage**: Fast localized 3D access (load one cube instead of hundreds of 2D slices)
- **Coordinate system**: Different from the slice-based system — see [vesuvius-build docs](https://github.com/spelufo/vesuvius-build)
- **Status**: Deprecated in favor of OME-Zarr; severely incomplete on cluster

---

## 10. OME-Zarr Standardized Format

The **recommended** modern format for accessing volume data. OME-Zarr is a chunked, compressed, multi-resolution array format:

### Standardization Process
1. **Intensity normalization**: Values mapped to the air–papyrus range
2. **Bit reduction**: Only the 5 most significant bits retained
3. **Data type**: uint16 → uint8 (halving storage)
4. **Compression**: Blosc + zstd
5. **Multi-resolution**: Pyramidal representation for fast access at different scales

### Available Files
| Scroll | File | Size (compressed) |
|---|---|---|
| Scroll 1A | `54keV_7.91um_Scroll1A.zarr` / `.7z` | 389 GB |
| Scroll 1B | `54keV_7.91um_Scroll1B.zarr` / `.7z` | 249 GB |
| Scroll 5 | `53keV_7.91um_Scroll5.zarr` / `.7z` | 622 GB |

### Code Reference
- Conversion tool: https://github.com/schillij95/scroll2zarr
- OME-Zarr spec: https://doi.org/10.1007/s00418-023-02209-1

---

## 11. ThaumatoAnakalyptor Outputs

ThaumatoAnakalyptor is an automated segmentation pipeline that finds papyrus surfaces without manual guidance.

### Scroll 1
```
thaumato_outputs/
├── scroll1_autosegmentation_20240821000000/    # August 2024 run
│   ├── model/                                  #   Trained model files
│   ├── predictions/                            #   Output predictions
│   └── working_mesh_window_*/                  #   ~40 mesh window directories
│       └── (mesh files for each spatial window)
└── scroll1_autosegmentation_20241003234631/    # October 2024 run
```

### Scroll 5
```
thaumato_outputs/
├── scroll5_thaumato_jan15/     # January 2025 run
│   ├── predictions/
│   └── working/
└── scroll5_thaumato_nov1/      # November 2024 run
    ├── predictions/
    └── working/
```

The `working_mesh_window_*` directories use naming convention:
- `working_mesh_window_ZSTART_ZEND_flatboi` — segments found in the Z range [ZSTART, ZEND]
- `_1` suffix indicates a second pass or alternative processing

---

## 12. Volumetric Instance Labels (Scroll 1 Only)

Manual annotations that identify individual papyrus sheets in the 3D volume. This is **ground truth data** for training segmentation models.

### Types of Labels

| Directory | Description | Use Case |
|---|---|---|
| `instance-labels/` | Raw per-cube instance annotations | Original annotations |
| `instance-labels-harmonized/` | Cross-boundary consistent IDs | **Recommended starting point** |
| `semantic-labels/` | Binary foreground/background masks | 3D U-Net papyrus detection |

### Format
- **Cube size**: 256 × 256 × 256 voxels
- **File format**: NRRD (Nearly Raw Raster Data)
- **Naming**: `z_y_x_volume.nrrd` (input) + `z_y_x_mask.nrrd` (labels)
- **Archive**: `instance-labels-harmonized.zip` (1.47 GB)

### Harmonization
In the raw instance labels, the same physical sheet of papyrus may have different IDs in adjacent cubes. The harmonized version assigns consistent IDs across cube boundaries so that each physical sheet has a unique ID.

---

## 13. Auxiliary Data

### Umbilicus (Scroll 1)
File: `umbilici/umbilicus-scroll1a_zyx.txt`

A list of (Z, Y, X) coordinates tracing the **center axis** of the scroll. This is the axis around which the papyrus is wound:
```
0, 2503, 4082       ← Z=0 (bottom of volume)
629, 2420, 4039      ← Z=629
1256, 2338, 4031     ← Z=1256
...
```
Used by segmentation algorithms to determine winding direction and layer ordering.

### Cross-Section Visualizations (Scroll 5)
```
working/PHerc172_53keV_7.91um/
├── PHerc172_53keV_7.91um_xz_slice_03349.png    # 141 MB — XZ cross-section
└── PHerc172_53keV_7.91um_yz_slice_04549.png    # 102 MB — YZ cross-section
```

### Wrap Labels (Scroll 5)
`working/wrap_labels.json` (1.3 MB) — JSON annotations describing the wrapping structure.

### Normal Grids (Scroll 5 Only)
```
normal_grids/
├── metadata.json    → {"grid-step":64, "sparse-volume":4, "spiral-step":20.0}
├── xy/ & xy_img/    → Normal vectors and their visualizations for XY planes
├── xz/ & xz_img/    → Normal vectors for XZ planes
└── yz/ & yz_img/    → Normal vectors for YZ planes
```
These encode the local surface orientation at each grid point, useful for ThaumatoAnakalyptor's segmentation pipeline.

---

## 14. Data Sizes & Storage Notes

### Approximate Sizes
| Component | Scroll 1 | Scroll 5 |
|---|---|---|
| Raw volume slices | ~1.7 TB (Scan A) + ~960 GB (Scan B) | ~2.4 TB |
| Volume grids | ~1.8 TB | ~1.5 TB |
| OME-Zarr standardized | 389 GB + 249 GB (compressed) | 622 GB (compressed) |
| Segments (all paths/) | ~hundreds of GB | ~tens of GB |
| Instance labels | 1.47 GB (harmonized zip) | N/A |
| **Total (estimated)** | **~7 TB** | **~5+ TB** |

### Storage Notes
- The data resides on `/home/atuin/` which is the **shared high-capacity storage filesystem** (likely Lustre/GPFS)
- Your workspace on `/home/hpc/` has limited quota — **do not copy full volumes**
- Use symlinks (already set up) and load data lazily in scripts
- For experiments, only load the specific segments/layers you need

---

## 15. Z-Layer Relevance for Ink Detection

This section connects the data structure to the project's core research question: **How does Z-layer selection affect ink detection?**

### How Ink Detection Models Use Z-Layers

The Grand Prize winning approach and similar models:

1. **Input**: A stack of Z-layer images (e.g., layers 15–49 for a 35-layer window), each being a 2D image sampled at a different depth from the papyrus surface
2. **Architecture**: A 3D or 2.5D CNN that processes the multi-layer stack
3. **Output**: A 2D probability map indicating ink presence per pixel

### Critical Parameters for Your Experiments
| Parameter | Typical Value | What It Controls |
|---|---|---|
| `start_layer` | ~15 | First Z-layer index to include |
| `end_layer` | ~49 | Last Z-layer index to include |
| `n_layers` | ~35 | Total number of layers used |
| `center_layer` | ~32 | The nominal surface layer |
| Layer stride | 1 | Every Nth layer (usually every layer) |

### Key Research Questions (Mapped to Data)
1. **"How are layers selected/ordered?"** → Examine how different segment PPMs define the surface, and which layers are fed to the model
2. **"When does adding layers stop improving predictions?"** → Layer-count ablation: train/test with 5, 10, 15, 20, 25, 30, 35 layers
3. **"Which depth patterns correlate with false positives?"** → Compare layer profiles at true-ink vs. false-positive locations
4. **"Which settings are stable across ROIs?"** → Test the same layer window on different segments

### Estimating Layer Positions
At 7.91 µm/voxel with 65 layers total:
- Layer 0 is ~253 µm below the nominal surface
- Layer 32 is at the surface
- Layer 64 is ~253 µm above the surface
- The papyrus itself is ~150 µm thick (~19 voxels)
- So the papyrus body roughly spans layers **23–41** (±center)
- Ink is expected at the surface, roughly layers **30–35**

---

## 16. Key Segment IDs for Experiments

### Scroll 1 — Notable Segments
| Segment ID | Notes |
|---|---|
| `20231231235900_GP` | **Grand Prize** segment — ⚠️ **NOT ON CLUSTER** (was in full download) |
| `20230503225234` | Early segment with full metadata (PPM, mask, cellmap, mesh, layers ✅) |
| `20230702185753` | Supersedes `20230702185752` (latest available on cluster) |
| `20230711201157` | Last segment currently on cluster |

### Scroll 5 — Notable Segments
| Segment ID | Notes |
|---|---|
| `20241025062040` | First segment with prediction data: `*_prediction_rotated_0_layer_17.png` |
| `20241127171800` | Most recent segment |

### Superseded Segments
Some segments have `_superseded` suffix — these are older versions replaced by newer re-segmentations. Use the **non-superseded** version for experiments.

---

## 17. Data Pipeline: From CT Scan to Ink

```
┌─────────────────┐
│   CT Scanner     │  Synchrotron X-ray tomography @ 7.91 µm
│   (Raw Data)     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   volumes/       │  Stack of 2D TIFF slices → 3D volume
│   (uint16 TIFs)  │  Each slice = one XY plane at a specific Z
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Segmentation    │  Find papyrus surfaces in 3D volume
│  (paths/)        │  Output: 3D mesh (.obj) + PPM (.ppm) + mask (.png)
│                  │  Tools: Volume Cartographer, ThaumatoAnakalyptor
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Layer Sampling  │  For each surface point, sample volume along its normal
│  (layers/)       │  → 65 layers of 2D images across the papyrus thickness
│                  │  This is the Z-layer data central to your research
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Ink Detection   │  Feed selected Z-layers to a ML model
│  (predictions)   │  Model: 3D/2.5D CNN (e.g., Grand Prize architecture)
│                  │  Output: 2D ink probability map
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Text Reading    │  Post-process ink maps → readable text
│  (visualization) │
└─────────────────┘
```

---

## 18. Known Gaps & Missing Data

### Current Status Summary (April 2026)

The cluster is experiencing **ongoing issues downloading the full scroll data**. Many large directories are absent.

| Component | Scroll 1 | Scroll 5 |
|---|---|---|
| **volumes/ (raw CT slices)** | ❌ MISSING | ❌ MISSING |
| **volumes_zarr_standardized/** | ❌ MISSING | ❌ MISSING |
| **volumes_zarr/** | N/A | ❌ MISSING |
| **volumes_masked/** | ❌ MISSING | N/A |
| **volume_grids/** | ⚠️ 11+10 cubes only | ❌ MISSING |
| **paths/ (segments)** | ⚠️ 178 of 284 | ⚠️ 23 of 25 |
| **layers/ (Z-layer data)** | ✅ 176/178 segments (TIF) | ✅ 23/23 segments (JPG) |
| **thaumato_outputs/** | ✅ Present | ✅ Present |
| **volumetric-instance-labels/** | ✅ Unpacked | N/A |
| **umbilici/** | ✅ Present | N/A |
| **GP segment** | ❌ NOT on cluster | N/A |

### Workaround: `vesuvius` Python Library

For any missing volume data, use the **`vesuvius`** Python library to stream data directly from the server:

```bash
pip install vesuvius
```

```python
import vesuvius

# Stream a volume slice without local download
# See https://pypi.org/project/vesuvius/ for full API
```

### Storage Policy
- **Do NOT** use `/home/atuin` to store your own data — reserved for scroll data
- Use `/home/hpc` (your workspace) or `/home/vault` for experiment outputs
- Filesystem docs: https://doc.nhr.fau.de/data/filesystems/

### Detailed Gap List

| Issue | Status | Impact |
|---|---|---|
| **Raw volume slices not on cluster** | Both scrolls missing `volumes/` | Use `vesuvius` library to stream; cannot read raw TIF slices locally |
| **OME-Zarr not on cluster** | Both scrolls missing zarr dirs | Use `vesuvius` library; zarr-based pipelines won't work locally |
| **Only 178/284 Scroll 1 segments** | Segments after 20230711 not downloaded | Missing later segments including Grand Prize segment |
| **Only 23/25 Scroll 5 segments** | 2 segments not yet downloaded | Minor impact |
| **Volume grids severely incomplete** | Scroll 1: 11+10 of ~7,889 cubes; Scroll 5: none | Grid-based access not viable |
| **Scroll 5 layers are JPG** | Lossy compression vs. Scroll 1 TIF | Intensity values in Scroll 5 layers are approximate |
| **2 Scroll 1 segments missing layers** | 176/178 have layers | Minor; use the 176 that have data |

### What IS Available for Experiments Right Now

Despite the gaps, **Z-layer ink detection experiments can proceed** because:
1. **176 Scroll 1 segments** have complete 65-layer TIF stacks
2. **23 Scroll 5 segments** have complete 65-layer JPG stacks
3. Segment metadata (PPM, mask, mesh, meta.json) is present
4. Instance labels are unpacked and ready
5. The `vesuvius` library can fill in raw volume data as needed

### Next Steps
1. **Install vesuvius**: `pip install vesuvius` — for streaming missing volume data
2. **Clone competition repos**: The GPW and GPW+ repositories contain the model code
3. **Start experiments with existing layers**: 176 Scroll 1 segments are ready for Z-layer ablation studies
4. **Monitor the data directory**: More data may appear as downloads complete

---

## Quick Reference Commands

```bash
# List all Scroll 1 segments
ls data/scroll1/segments/ | grep -v index          # → 178 segments

# Count layers in a segment
ls data/scroll1/segments/20230503225234/layers/*.tif | wc -l   # → 65

# Scroll 5 layers (note: JPG format)
ls data/scroll5/segments/20241025062040/layers/*.jpg | wc -l   # → 65

# Read segment metadata
cat data/scroll1/segments/20230503225234/meta.json

# Check what's available via vesuvius library
pip install vesuvius
python -c "import vesuvius; help(vesuvius)"
```

---

*Documentation generated: March 9, 2026*
*Last updated: April 7, 2026 — reflecting partial download state and vesuvius streaming workaround*
*Data source: `/home/atuin/b292dc/b292dc10/Herculaneum/`*
*Workspace: `/home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection/`*
