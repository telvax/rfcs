# RFC: `std.frame.from_image_dir`, a Frame from a folder of images

* Status: draft
* Pull request: #45
* Issues: telvax/telvax#588
* Related: RFC 0030 (`std.image`), RFC 0034 (script mode and dynamic frames)
* Implementation: (link, when there is one)

## Summary

Add `std.frame.from_image_dir(path, classes?, limit?)` to build a `Frame` of `file,label` rows from a directory whose
immediate subdirectories are classes (`train/apple/0.jpg`, `train/banana/0.jpg`, ...). The label comes from the folder
name, so a Kaggle-style image dataset can be ingested entirely in Telvax instead of emitting CSVs with `find`/`awk`.

## Motivation

The Kaggle fruit migration example currently needs a shell one-liner plus a fallback for a flat layout just to make the
CSV that `frame.read_csv` reads:

```sh
find /kaggle/input/fruits-classification/Fruits\ Classification/train -name '*.jpg' \
  | awk -F/ '{print $0 "," $(NF-1)}' > train.csv
```

That conversion is outside the language: it cannot be checked, it differs between shells, and it has to be repeated in a
notebook cell before every run. Telvax already decodes images (`std.image.load`, RFC 0030), runs a frozen backbone
(`std.onnx`) and reads dynamic frames (`std.frame.read_csv`, RFC 0034). The missing piece is turning the folder layout
itself into a frame.

The code we want to write:

```telvax
fn main(root = "data", classes = ["apple", "banana", "grape"]):
    train = std.frame.from_image_dir(f"{root}/train", classes, 1000)?
    for r in train.rows():
        print(r.get("file").unwrap().as_text().unwrap())
```

No shell, no CSV, no second language in the notebook.

## Design

```text
std.frame.from_image_dir(
    path: Text,
    classes?: List[Text],
    limit?: Int
) -> Result[Frame, Text]
```

The result is a dynamic `Frame` with exactly two columns, `file: Text` and `label: Text`, in that order, so the existing
`frame.rows()`, `frame.column("label")` and script-mode row access work unchanged. It needs the `fs.read` capability,
like `std.frame.read_csv`.

### Label derivation and layout

* `path` is the root whose **immediate subdirectories are classes**. Only files directly inside those subdirectories
  are considered; the helper does not recurse.
* The label of a row is the name of its parent directory, exactly as it appears on disk: `train/apple/0.jpg` gives
  `label = "apple"`. It is not derived from the file name, and no case folding or transliteration is applied.
* `file` is `path + "/" + class + "/" + filename`, keeping the spelling of `path` the caller passed so
  `std.image.load(row_file)` resolves from the program's working directory. A trailing `/` on `path` is accepted.
* Files with extension `.jpg`, `.jpeg` or `.png`, compared case-insensitively, are included. Other files
  (`README.txt`, `.ipynb_checkpoints`, hidden files) are skipped; no image is decoded while building the frame.
* Rows are ordered by class, then by file name within a class: classes in the order given in `classes`, or sorted by
  name when the argument is omitted; files sorted lexicographically. The order is deterministic on every machine so a
  benchmark or a train/valid split is reproducible.

### `classes`: filtering and label order

* When `classes` is omitted, every immediate subdirectory of `path` is a class.
* When `classes` is given, only those folders are read, in the order listed. This fixes the label order for a head
  trained elsewhere and lets a caller skip classes without deleting them from disk.
* A name in `classes` that is not a directory under `path` is an `Err` naming the path and the class; the helper never
  silently drops a requested class. A class directory with no matching files contributes no rows and is not an error.
* `classes = []` gives an empty frame with the two columns, not an error.

### `limit`: per-class cap

* `limit` is the maximum number of rows taken **per class**, after sorting the files. `0` (the default when omitted)
  means no limit; a negative value is an `Err` naming the argument.
* The cap is applied per class, not to the whole frame: `limit = 1000` with five classes gives at most 5000 rows. It
  makes the "first 1000 images per class" step of the Kaggle notebook a single argument instead of an `awk` counter.

### Errors

All failures are `Err` values naming the path or the argument, never panics:

```text
std.frame.from_image_dir: `data/train` is not a directory
std.frame.from_image_dir: class `kiwi` is not a directory under `data/train`
std.frame.from_image_dir: limit is -1; it is 0 for all files or a positive number per class
std.frame.from_image_dir: cannot read `data/train/apple`: permission denied
```

A flat layout (image files directly in `path`, no class subdirectories) is not supported by this helper: it returns an
`Err` explaining the expected `path/<class>/*.jpg` layout. Callers with a flat layout keep using `frame.read_csv` or
build the frame themselves. Listing a directory needs `fs.read`; reading a file does not happen here.

## Alternatives

* **`std.image.load_dir(path)` returning tensors.** RFC 0030 left a batch loader as an open question. It would decode
  every image up front, which is wrong for a 5000-image split: the pipeline preprocesses and batches lazily. Returning a
  frame of paths keeps the existing `preprocess`/`run_batch` stages untouched.
* **`std.image.dataset(path)`.** The name suggests decoded image data rather than a table of paths and labels. The frame
  API already has `read_csv` and `rows()`, so putting the helper in `std.frame` makes the result and its methods obvious.
* **Keep the shell one-liner in the notebook.** It works today but is unchecked code outside Telvax, needs a different
  spelling on Windows, and breaks on class names with spaces; the helper removes all three problems.
* **Infer labels from file names** (`apple_00.jpg`). Kaggle datasets use class folders, and the folder name is the
  label the notebook already uses. Guessing from file names would be a second, inconsistent rule.
* **Recurse into subdirectories.** It would help nested layouts but makes the label ambiguous (first folder? last
  folder?) and can pull in unrelated files. A single, explicit level is enough for the dataset this RFC targets; deeper
  layouts can be flattened before calling the helper.

## Open questions

* Whether to add an `extensions` argument for datasets that use `.bmp` or `.webp`; this RFC fixes the set to the three
  extensions `std.image` is designed to decode (`.jpg`, `.jpeg`, `.png`), and other formats still need a CSV.
* Whether symlinked class directories should be followed. This RFC treats only real directories as classes; following
  symlinks would need a rule about loops.
* Whether a flat-layout fallback belongs in a separate `std.frame.from_file_list(paths, labels)`; left for later.
