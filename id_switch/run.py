#!/usr/bin/env python3
"""Switch YOLO class ids according to a name-based mapping.

map.json format:
    {
        "old_id": {"car": 0, "bike": 1, "bus": 2},
        "new_id": {"car": 1, "bike": 0, "bus": 2}
    }

Usage:
    python3 id_switch/run.py --map map.json --folder ./labels --yaml data.yaml
    python3 id_switch/run.py --map map.json --folder ./dataset --yaml data.yaml

--folder can be a labels folder, or a dataset root split as
dataset/{train,val,test}/labels (every "labels" folder found is processed).

Steps:
    1. Copy the label files (and data.yaml) to a backup folder "label_bak"
       next to --folder, keeping the folder structure (images are not copied).
    2. Rewrite the class id (first token) of every line in every .txt label file.
    3. Rewrite the `names` (and `nc`) fields of data.yaml with the new ids.
"""
import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

try:
    import yaml
    from tqdm import tqdm
except ImportError as e:
    sys.exit(f"Missing dependency ({e.name}): pip install -r id_switch/requirements.txt")

SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_path(p):
    """Resolve a path relative to cwd, falling back to the script directory."""
    path = Path(p)
    if path.exists():
        return path
    alt = SCRIPT_DIR / p
    if alt.exists():
        return alt
    return path


def load_map(map_path):
    with open(map_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "old_id" not in data or "new_id" not in data:
        sys.exit(f"{map_path}: must contain 'old_id' and 'new_id'")

    old_ids = {name: int(i) for name, i in data["old_id"].items()}
    new_ids = {name: int(i) for name, i in data["new_id"].items()}

    missing = set(old_ids) - set(new_ids)
    if missing:
        sys.exit(f"Classes in old_id but not in new_id: {sorted(missing)}")
    if len(set(old_ids.values())) != len(old_ids):
        sys.exit("Duplicate ids in old_id")
    if len(set(new_ids.values())) != len(new_ids):
        sys.exit("Duplicate ids in new_id")

    id_map = {old_ids[name]: new_ids[name] for name in old_ids}
    return old_ids, new_ids, id_map


def find_label_files(folder):
    """Collect label .txt files.

    Supports:
      - a plain labels folder:            labels/**/*.txt
      - a split dataset:                  dataset/{train,val,test}/labels/**/*.txt
      - any layout with "labels" folders: dataset/**/labels/**/*.txt
    """
    label_dirs = sorted(d for d in folder.rglob("labels") if d.is_dir())
    # Drop nested "labels" dirs already covered by a parent "labels" dir
    label_dirs = [d for d in label_dirs if not any(p in label_dirs for p in d.parents)]
    if folder.name == "labels" or not label_dirs:
        label_dirs = [folder]

    files = set()
    for d in label_dirs:
        files.update(p for p in d.rglob("*.txt") if p.name != "classes.txt")
    return label_dirs, sorted(files)


def make_backup(folder, files, yaml_path):
    backup = folder.parent / "label_bak"
    if backup.exists():
        backup = folder.parent / f"label_bak_{datetime.now():%Y%m%d_%H%M%S}"
    backup.mkdir(parents=True)
    # Copy only label files (not images), keeping the dataset structure
    for f in tqdm(files, desc="Backup", unit="file"):
        dst = backup / f.relative_to(folder.parent)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
    if yaml_path is not None:
        shutil.copy2(yaml_path, backup / yaml_path.name)
    return backup


def switch_labels(files, id_map):
    files_done = changed_lines = 0
    unknown = {}
    for txt in tqdm(files, desc="Switch ids", unit="file"):
        lines = txt.read_text(encoding="utf-8").splitlines()
        out = []
        for ln, line in enumerate(lines, 1):
            parts = line.split()
            if not parts:
                out.append(line)
                continue
            try:
                cid = int(parts[0])
            except ValueError:
                tqdm.write(f"  [warn] {txt}:{ln}: bad class id '{parts[0]}', kept as is")
                out.append(line)
                continue
            if cid not in id_map:
                unknown[cid] = unknown.get(cid, 0) + 1
                out.append(line)
                continue
            parts[0] = str(id_map[cid])
            out.append(" ".join(parts))
            changed_lines += 1
        txt.write_text("\n".join(out) + ("\n" if out else ""), encoding="utf-8")
        files_done += 1
    return files_done, changed_lines, unknown


def update_yaml(yaml_path, old_ids, new_ids):
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    # Sanity check: existing names should match old_id
    names = data.get("names")
    if names is not None:
        current = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
        expected = {i: n for n, i in old_ids.items()}
        if current != expected:
            print(f"  [warn] data.yaml names {current} do not match old_id {expected}")

    id_to_name = {i: n for n, i in new_ids.items()}
    max_id = max(id_to_name)
    if sorted(id_to_name) == list(range(max_id + 1)) and not isinstance(names, dict):
        data["names"] = [id_to_name[i] for i in range(max_id + 1)]
    else:
        data["names"] = dict(sorted(id_to_name.items()))
    data["nc"] = len(id_to_name)

    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
    return data["names"]


def main():
    ap = argparse.ArgumentParser(description="Switch YOLO label class ids using a name map.")
    ap.add_argument("--map", required=True, help="map.json with old_id / new_id")
    ap.add_argument("--folder", required=True, help="labels folder, or dataset root with train/val/test/labels")
    ap.add_argument("--yaml", help="data.yaml to update")
    ap.add_argument("--no-backup", action="store_true", help="skip creating label_bak")
    args = ap.parse_args()

    map_path = resolve_path(args.map)
    folder = Path(args.folder).resolve()
    yaml_path = Path(args.yaml).resolve() if args.yaml else None

    if not map_path.is_file():
        sys.exit(f"Map file not found: {args.map}")
    if not folder.is_dir():
        sys.exit(f"Labels folder not found: {folder}")
    if yaml_path is not None and not yaml_path.is_file():
        sys.exit(f"YAML file not found: {yaml_path}")

    old_ids, new_ids, id_map = load_map(map_path)
    print("Id mapping:")
    for name, oid in sorted(old_ids.items(), key=lambda x: x[1]):
        print(f"  {name}: {oid} -> {new_ids[name]}")

    label_dirs, files = find_label_files(folder)
    print(f"Found {len(files)} label files in {len(label_dirs)} folder(s):")
    for d in label_dirs:
        print(f"  {d}")
    if not files:
        sys.exit("No label files found.")

    if not args.no_backup:
        backup = make_backup(folder, files, yaml_path)
        print(f"Backup created: {backup}")

    files, lines, unknown = switch_labels(files, id_map)
    print(f"Label files processed: {files}, lines remapped: {lines}")
    if unknown:
        print(f"  [warn] ids not in map (left unchanged): {unknown}")

    if yaml_path is not None:
        names = update_yaml(yaml_path, old_ids, new_ids)
        print(f"Updated {yaml_path.name} names: {names}")

    print("Done.")


if __name__ == "__main__":
    main()
