<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/av2-tracer-logo-dark.svg">
    <img src="assets/av2-tracer-logo-light.svg" alt="av2-tracer" width="480">
  </picture>
</p>

# av2-tracer

An AV2 video and AVIF image decoder in pure Rust, with no dependencies and no unsafe code.

## Status

The decoder has all the coding tools of the specification, and no gaps that are known:

- Reading IVF and OBU files
- Videos with 8 or 10 bits, in all chroma layouts, with all block sizes, prediction modes and
  transforms
- Inter frames: motion vectors with all their predictions, warps, two references with masks, optical
  flow, interpolated blocks and frames, references of another size, and partial updates
- Bridge frames, which are smaller copies of other frames
- Videos with several layers, such as versions of each picture in different sizes, and several videos
  in one stream
- Intra block copy, which videos of screens use
- Lossless videos, palettes, segments and tiles
- Quantization matrices, also those that are sent with the video
- All filters: deblocking, CDEF, CCSO, the guided detail filter and loop restoration
- Film grain, which is added to the frames that are shown

Every pixel is the same as with the reference software in 650 test videos made for this
project. Damaged files give errors, and never a panic.

### Images

AVIF images whose pictures are compressed with AV2 can be decoded too:

- Transparency, ICC profiles, Exif and XMP
- Images made of tiles, and images that are cropped, turned or flipped
- Images with several layers, of which the best one is shown
- Animations
- RGB samples with 8 or 10 bits

**This part is experimental**, because the AVIF specification does not say yet how to store AV2. The
decoder reads the files that [libavif](https://github.com/AOMediaCodec/libavif) writes, whose support
for AV2 is experimental too. It also accepts the configuration of the
[draft for AV2 in MP4 files](https://github.com/AOMediaCodec/av2-isobmff). If the final format is
different, such files may no longer work.

Gain maps, overlays, grids of grids, and transparency that is a layer of the AV2 video are not
supported. AVIF images with AV1 are refused:
[av1-tracer](https://github.com/Xzpy909/av1-tracer) decodes them.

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
// The frames that are still waiting, because others could have been shown before them
let last_frames = decoder.finish();
```

If a video has several versions of each picture, all of them come out one after the other.
`Frame::layer` tells which version it is, and `Frame::stream` tells different videos in the same
stream apart.

AVIF images become RGB samples:

```rust
use av2_tracer::avif::{self, Pixels};

let image = avif::decode(&file)?;
match image.pixels {
    Pixels::U8(samples) => { /* `image.channels` samples for each pixel */ }
    Pixels::U16(samples) => { /* The same, with `image.bit_depth` bits */ }
}
```

`avif::Animation` gives the frames of animated images, and how long to show them.

An example writes the decoded frames as raw samples, one plane after the other:

```
cargo run --release --example av2dec -- input.ivf output.yuv
```

Another one converts AVIF images to PPM, or to PAM if they are transparent:

```
cargo run --release --example avif2ppm -- input.avif output.ppm
```

## Tests

`cargo test` decodes the small videos in `tests/data`, and damaged versions of them. The videos show
pictures that FFmpeg generates, made-up screens, or patterns that move.
`cargo test --release -- --ignored` encodes more videos and compares every pixel with the reference
software. It needs `ffmpeg`, and `avmenc` and `avmdec` from
[AVM](https://github.com/AOMediaCodec/avm).

The AVIF files in `tests/data` were made with libavif and AVM. They show patterns that the tests can
calculate.

## Origin

The decoder is written from the [AV2 specification](https://av2.aomedia.org/), version 1.0.0. The
tables in `src/tables` are taken from it. The part for images follows the
[AVIF specification](https://aomediacodec.github.io/av1-avif/), which is about AV1, as far as it fits.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option.

If you pass on av2-tracer or a program that contains it, please give credit: keep the copyright line and
the text of the license that you chose. With the Apache License, [NOTICE](NOTICE) belongs to it too.
