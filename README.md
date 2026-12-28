<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/av2-tracer-logo-dark.svg">
    <img src="assets/av2-tracer-logo-light.svg" alt="av2-tracer" width="480">
  </picture>
</p>

# av2-tracer

An AV2 video decoder in pure Rust, with no dependencies and no unsafe code.

## Status

At the start of development. What works:

- Reading IVF and OBU files
- Decoding intra frames with 8 or 10 bits, in all chroma layouts, with all block sizes, prediction
  modes and transforms
- Lossless videos, palettes, segments, quantization matrices and tiles

Every pixel is the same as with the reference software in 83 test videos made for this
project. Damaged videos give errors, and never a panic.

What is missing gives an error that says so. Most AV2 videos need some of it, so for now only
videos made with the right settings can be decoded:

- Filters: deblocking, CDEF, CCSO, the guided detail filter and loop restoration
- Intra block copy, which videos of screens use
- Inter frames
- Film grain, quantization matrices sent with the video, and videos with several layers

## Use

```rust
use av2_tracer::{Decoder, StreamReader};

let mut decoder = Decoder::new();
for packet in StreamReader::new(&file)? {
    for frame in decoder.decode(packet?)? {
        for plane in frame.planes() {
            for row in plane.rows() {
                // The samples of a row, as `u16` for all bit depths
            }
        }
    }
}
```

An example writes the decoded frames as raw samples, one plane after the other:

```
cargo run --release --example av2dec -- input.ivf output.yuv
```

## Tests

`cargo test` decodes the small videos in `tests/data`, and damaged versions of them. The videos show
pictures that FFmpeg generates. `cargo test --release -- --ignored` encodes more videos and compares
every pixel with the reference software. It needs `ffmpeg`, and `avmenc` and `avmdec` from
[AVM](https://github.com/AOMediaCodec/avm).

## Origin

The decoder is written from the [AV2 specification](https://av2.aomedia.org/), version 1.0.0. The
tables in `src/tables` are taken from it.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option.
