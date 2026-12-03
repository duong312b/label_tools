# label_tools

Small command-line tools for working with YOLO-format datasets.

| Tool | What it does |
|------|--------------|
| [id_switch](#id_switch) | Change class ids in YOLO label files and update `data.yaml` to match |
| [augment](#augment) | Create augmented copies of images (flip, brightness, weather) with matching labels |

More tools will be added later.

## Install

Requires Python 3.8+. One file installs what every tool needs:

```bash
pip install -r requirements.txt   # numpy, opencv-python, pyyaml, tqdm
```

---

## id_switch

Changes the class ids in YOLO label files using a mapping by class name, and rewrites `names` / `nc` in `data.yaml` to match. Before changing anything, it backs up the original labels and `data.yaml` to a `label_bak/` folder.

### Write the map

Create a JSON file with each class's current id (`old_id`) and the id you want it to have (`new_id`):

```json
{
    "old_id": { "car": 0, "bike": 1, "bus": 2 },
    "new_id": { "car": 1, "bike": 0, "bus": 2 }
}
```

The mapping above swaps `car` and `bike` (0 → 1, 1 → 0) and keeps `bus` at 2. Each swap is applied once to the original id, so swaps don't chain.

Rules:
- Every class in `old_id` must also be in `new_id`.
- Ids must be unique within `old_id` and within `new_id`.
- A class that appears only in `new_id` is added to `data.yaml`.

An example is in [id_switch/map.json](id_switch/map.json). If the `--map` path isn't found from the current folder, the tool also looks in `id_switch/`.

### Run

```bash
python3 id_switch/run.py --map map.json --folder <labels or dataset folder> --yaml data.yaml
```

| Option | Required | Description |
|--------|----------|-------------|
| `--map` | yes | The JSON map file. |
| `--folder` | yes | A `labels` folder, or a dataset root that contains `labels` folders (see below). |
| `--yaml` | no | The `data.yaml` to update. Leave it out to change only the label files. |
| `--no-backup` | no | Skip creating `label_bak/`. |

### Supported folder layouts

**Split dataset**: pass the dataset root. Every folder named `labels` inside it is processed.

```
dataset/
├── train/
│   ├── images/
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

```bash
python3 id_switch/run.py --map map.json --folder ./dataset --yaml data.yaml
```

**Single labels folder**: pass the folder itself. Subfolders are included.

```bash
python3 id_switch/run.py --map map.json --folder ./labels --yaml data.yaml
```

Only `.txt` files inside `labels` folders are changed. Images and `classes.txt` are left alone.

### What happens

1. **Backup**: label files and `data.yaml` are copied to `label_bak/` next to `--folder`, keeping the same structure (images aren't copied). If `label_bak/` already exists, a new `label_bak_<YYYYmmdd_HHMMSS>/` is created instead, so earlier backups are never overwritten.
   ```
   label_bak/
   ├── data.yaml
   └── dataset/
       ├── train/labels/...
       ├── val/labels/...
       └── test/labels/...
   ```
2. **Change ids**: the first number on each line of every label file is changed using the map. Both bounding-box and segmentation (polygon) labels work.
3. **Update `data.yaml`**: `names` is rewritten in the new id order and `nc` is set to the number of classes. All other keys are kept.

Example output:

```
Id mapping:
  car: 0 -> 1
  bike: 1 -> 0
  bus: 2 -> 2
Found 150 label files in 3 folder(s):
  .../dataset/test/labels
  .../dataset/train/labels
  .../dataset/val/labels
Backup: 100%|██████████| 150/150 [00:00<00:00, 2899.74file/s]
Backup created: .../label_bak
Switch ids: 100%|██████████| 150/150 [00:00<00:00, 6828.07file/s]
Label files processed: 150, lines remapped: 450
Updated data.yaml names: ['bike', 'car', 'bus']
Done.
```

### Warnings

- **Ids not in the map** are left unchanged and counted in a warning, for example `ids not in map (left unchanged): {7: 150}`.
- **Lines that don't start with a number** are left unchanged, with a warning that names the file and line.
- **`data.yaml` names that don't match `old_id`** produce a warning. Check that you're using the right map for this dataset.

### Notes

- **Run it only once per dataset.** Running it again applies the map again: a swap like car ↔ bike would put the ids back where they started.
- **Comments in `data.yaml` are lost** when the file is saved again. The original, with its comments, is in `label_bak/`.
- **To undo**, copy the files from `label_bak/` back over the dataset and `data.yaml`.

---

## augment

Creates augmented copies of every image in a dataset, plus matching YOLO labels. Original images and labels are kept. Each enabled augment type adds one new image next to the original:

```
img001.jpg  ->  img001_flip_h.jpg, img001_rain.jpg, img001_fog.jpg, ...
img001.txt  ->  img001_flip_h.txt, img001_rain.txt, img001_fog.txt, ...
```

### Augment types

| Type | Effect | Label |
|------|--------|-------|
| `flip_h` | Horizontal flip (mirror left/right) | Flipped |
| `flip_v` | Vertical flip (upside down) | Flipped |
| `brightness_up` | Brighter image | Copied |
| `brightness_down` | Darker image | Copied |
| `sunny` | Warm tint, more contrast, sun glare near the top | Copied |
| `rain` | Rain streaks, slightly darker and less colorful | Copied |
| `fog` | Uneven haze, denser toward the top | Copied |

### Write the config

Set each type to `1` to enable it or `0` to skip it. A type left out counts as `0`.

```json
{
    "augment": {
        "flip_h": 1,
        "flip_v": 0,
        "brightness_up": 1,
        "brightness_down": 1,
        "sunny": 1,
        "rain": 1,
        "fog": 1
    },
    "params": {
        "brightness_up": { "factor": 1.3 },
        "brightness_down": { "factor": 0.7 },
        "sunny": { "intensity": 0.6 },
        "rain": { "drops": 1500, "length": 20, "angle": -10 },
        "fog": { "intensity": 0.5 }
    }
}
```

`params` is optional. Any value left out uses the default shown above.

| Type | Param | Meaning |
|------|-------|---------|
| `brightness_up` / `brightness_down` | `factor` | Brightness multiplier. Above 1 is brighter, below 1 is darker. |
| `sunny` | `intensity` | Strength of tint and glare, 0–1. |
| `rain` | `drops` | Number of streaks for a 640×640 image (scaled to the image size). |
| `rain` | `length` | Streak length in pixels at 640 px (scaled to the image size). |
| `rain` | `angle` | Streak angle in degrees from vertical. |
| `fog` | `intensity` | Haze density, 0–1. |

An example is in [augment/config.json](augment/config.json). If the `--config` path isn't found from the current folder, the tool also looks in `augment/`.

### Run

```bash
python3 augment/run.py --config config.json --folder ./dataset
```

| Option | Required | Description |
|--------|----------|-------------|
| `--config` | yes | The JSON config file. |
| `--folder` | yes | Dataset root. The whole tree is scanned for images. |
| `--workers` | no | Number of images processed in parallel (default 4). |
| `--seed` | no | Random seed, so `sunny`, `rain` and `fog` give the same result every run. |
| `--overwrite` | no | Recreate augmented images that already exist. |

### How images and labels are matched

Every image (`.jpg .jpeg .png .bmp .tif .tiff .webp`) under `--folder` is processed. Images inside a `labels` folder are ignored. Each image's label is found by replacing the last `images` folder in its path with `labels`:

```
dataset/train/images/img001.jpg  ->  dataset/train/labels/img001.txt
```

If the path has no `images` folder, the label is expected next to the image (`img001.jpg` → `img001.txt`). New labels are written to the same kind of location.

This works for any split layout, for example `dataset/{train,val,test}/{images,labels}` or `dataset/{images,labels}/{train,val,test}`.

Example output:

```
Enabled: flip_h, brightness_up, brightness_down, sunny, rain, fog
Found 6 images, will create up to 36 new images
Augment: 100%|██████████| 6/6 [00:00<00:00, 26.48img/s]
New images written: 36
  [warn] images without a label file (no label written): 2
Done.
```

### Notes

- **Running it again is safe.** Images whose name already ends in `_<type>` are treated as augmented and aren't augmented again, and outputs that already exist are skipped. To add a type later, enable it and run again; only the new type is created. Use `--overwrite` to recreate everything.
- **Images without a label file** still get augmented images but no label, so YOLO treats them as background, the same as the original. They are counted in a warning.
- **Label formats:** bounding boxes (`cls x y w h`) and segmentation polygons (`cls x1 y1 x2 y2 ...`) are supported. Pose/keypoint labels aren't: flips would move the keypoints incorrectly.
- **Flips and class meaning:** if a class depends on direction (for example `turn_left` / `turn_right` signs), a flip makes its label wrong. Turn off `flip_h` or `flip_v` for such datasets.
- **Output keeps the original format.** JPEG files are saved at quality 95.
- **Disk space:** each enabled type adds roughly one full copy of the dataset's images.
- **Augment only the training split** if you want an unbiased validation score. Point `--folder` at `dataset/train`, not the whole dataset.
