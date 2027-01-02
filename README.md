<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/av2-tracer-logo-dark.svg">
    <img src="assets/av2-tracer-logo-light.svg" alt="av2-tracer" width="480">
  </picture>
</p>

# av2-tracer

An AV2 video and AVIF image decoder and encoder in pure Rust, with no dependencies. The only unsafe code
is for vector instructions, in one small module, and one line that lets the threads of the encoder share
their work.

It is still in development.

- **Videos:** decodes IVF and OBU files with 8 or 10 bits, in all chroma layouts, with all coding tools
  of the specification. Every pixel is the same as with the reference software in 650 test videos. The
  encoder predicts frames from both sides, and starts new scenes with key frames. It has no target for
  the bitrate yet.
- **Images:** decodes and encodes AVIF images with transparency, ICC profile, Exif and XMP, also
  without any loss. It decodes animated ones too. This is experimental, because the AVIF specification
  does not say yet how to store AV2.
- **Damaged files** give errors, and never a panic.

[What works, and what is not supported](docs/status.md)

## Use

```rust
use av2_tracer::avif::{self, EncodeOptions, Image};
use av2_tracer::{Decoder, StreamReader};

// Decode a video
let mut decoder = Decoder::new();
for packet in StreamReader::new(&file)? {
    for frame in decoder.decode(packet?)? {
        // The samples are in `frame.planes()`
    }
}
let last_frames = decoder.finish();

// Decode an AVIF image
let image = avif::decode(&file)?;

// Encode one
let image = Image::srgb(width, height, 4, samples);
let file = avif::encode(&image, &EncodeOptions::default())?;
```

Or try the example programs:

```
cargo run --release --example av2dec -- input.ivf output.yuv
cargo run --release --example avif2ppm -- input.avif output.ppm
cargo run --release --example ppm2avif -- --quality 70 input.ppm output.avif
cargo run --release --example av2enc -- --quantizer 90 --speed 4 input.y4m output.ivf
```

[How to use it](docs/usage.md) explains the rest: encoding videos, animated images, speed levels,
threads, and all programs.

## Speed and size

**Encoder:** Photos are 11 to 13 % smaller than those from AVM, the reference encoder, with the same
SSIMULACRA2 score, which measures how different pictures look to people. Screenshots and drawings are
35 % smaller. Both take 4 to 6 % of its time. Videos are about as large as those from
[av1-tracer](https://github.com/Xzpy909/av1-tracer) so far, and take 1.5 to 1.7 times as long. Anime is
6 % smaller.
[All measurements of the encoder](docs/encoder-benchmarks.md)

## Development

[How to run the tests, and what the version numbers mean](docs/development.md)

[What changed](CHANGELOG.md)

## Origin

The code is written from the [AV2 specification](https://av2.aomedia.org/), version 1.0.0. The
tables in `src/tables` are taken from it. The part for images follows the
[AVIF specification](https://aomediacodec.github.io/av1-avif/), which is about AV1, as far as it fits.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option.

If you pass on av2-tracer or a program that contains it, please give credit: keep the copyright line and
the text of the license that you chose. With the Apache License, [NOTICE](NOTICE) belongs to it too.
