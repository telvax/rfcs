# RFC: `std.image`, image decoding and preprocessing

* Status: implemented
* Pull request: #30
* Issues: telvax/telvax#532
* Implementation: telvax/telvax#533

## Summary

Add a standard-library module to decode JPEG and PNG files into typed tensors, resize them and normalize them, so a
vision pipeline can be written entirely in Telvax instead of preprocessing images in Python.

## Motivation

A Kaggle image-classification notebook currently needs TensorFlow just to turn files into tensors:

```python
image = tf.io.read_file(image_path)
try:
    image = tfi.decode_jpeg(image, channels=3)
except:
    image = tfi.decode_png(image, channels=3)
image = tfi.convert_image_dtype(image, tf.float32)
image = tfi.resize(image, (160, 160))
```

Telvax can run a frozen MobileNetV2 from ONNX (`std.onnx`) and compute metrics (`std.ml`), but has no way to read an
image file. The missing piece forces the Python preprocessing stage and the file-conversion step in the middle of
the pipeline.

## Design

```telvax
let img = std.image.load("train/apple/0.jpg")?
let x = std.image.resize(img, (160, 160))     # Tensor[f32, 160, 160, 3], values 0..1
let batch = std.onnx.floats(std.tensor.to_vec(x), [1, 160, 160, 3])
```

* `std.image.load(path: Text) -> Result[Tensor[f32, H, W, 3], Text]` decodes JPEG or PNG by content sniffing, not by
  extension. Any other format is an `Err` naming the path and the formats supported.
* `std.image.decode(bytes: Bytes) -> Result[Tensor[f32, H, W, 3], Text]` does the same from bytes already in memory,
  so an uploaded image (`req.uploads()`) can be classified without writing it to disk.
* `std.image.resize(t: Tensor[f32, H, W, 3], width: Int, height: Int) -> Tensor[f32, height, width, 3]` uses
  bilinear sampling; dimensions must be positive, and the channel count must stay 3.
* `std.image.normalize(t: Tensor[f32, H, W, 3], mean: List[Float], std: List[Float]) -> Tensor[f32, H, W, 3]`
  applies `(t - mean) / std` per channel; the lists must have three finite values and `std` must be positive.
* Decoded pixels are `f32` in `0..=1` in RGB order. Alpha, when present, is dropped. EXIF rotation is applied.
* Needs `fs.read` for `load`; `decode` needs no capability. `resize` and `normalize` are pure and lower to the native
  backend where tensor ops are supported.
* Errors are values: a corrupt file or a wrong dimension is an `Err` that names the path or the argument, never a
  panic. A size limit of 100 MB per decoded file prevents a malicious upload from exhausting memory.

## Alternatives

* **Keep preprocessing in Python and export raw float files.** It works today but keeps two languages and a
  conversion step in every training/inference run; it is what this RFC replaces.
* **Depend on the `onnx` build and fold preprocessing into an ONNX graph.** It would remove the std module but require
  shipping a preprocessor model with every vision program and would hide simple errors inside the graph.
* **Expose the whole `image` crate API.** Too large and unstable; the four functions above cover the Kaggle workflow
  and can grow deliberately.

## Open questions

* Whether `load` should also accept WebP and GIF once there is a use for them; this RFC says no.
* Whether a batch loader (`std.image.load_dir`) belongs here or in the data-pipeline module; left for later.
* How much of `resize`/`normalize` to lower natively in the first implementation; the interpreter path is required,
  the native path is desirable but can follow.
