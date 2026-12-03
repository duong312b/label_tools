# label_tools

Small command-line tools for working with YOLO-format datasets.

| Tool | What it does |
|------|--------------|
| [id_switch](#id_switch) | Change class ids in YOLO label files and update `data.yaml` to match |

More tools will be added later.

---

## id_switch

Changes the class ids in YOLO label files using a mapping by class name, and rewrites `names` / `nc` in `data.yaml` to match. Before changing anything, it backs up the original labels and `data.yaml` to a `label_bak/` folder.

### Install

Requires Python 3.8+.

```bash
pip install -r id_switch/requirements.txt   # pyyaml, tqdm
```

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
