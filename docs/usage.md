# How to use av2-tracer

## Videos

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

`StreamReader` reads files that hold nothing but AV2: IVF and OBU. For other files, a demuxer gives the
packets.

## Images

```rust
use av2_tracer::avif::{self, Animation, Pixels};

let image = avif::decode(&file)?;
match image.pixels {
    Pixels::U8(samples) => {
        // `image.channels` samples for each pixel: red, green, blue, and alpha if there is some
    }
    Pixels::U16(samples) => {
        // The same for images with 10 bits, see `image.bit_depth`
    }
}

for frame in Animation::open(&file)?.frames() {
    let frame = frame?;
    // Show `frame.image` for `frame.duration`.
}
```

`avif::read_info` gives the size and format without decoding, and `avif::read_exif` and
`avif::read_xmp` give the metadata. The colors stay as they are in the file. `image.color` and
`image.icc_profile` tell what they mean.

## Encoding

An image needs its pixels as red, green and blue, with or without alpha, or as gray:

```rust
use av2_tracer::avif::{self, EncodeOptions, Image};

let image = Image::srgb(width, height, 4, samples);
let mut options = EncodeOptions::default();
options.quality = 70; // From 0 to 100, which loses nothing
options.exif = exif;
let file = avif::encode(&image, &options)?;
```

For other colors and for more than 8 bits, fill in the fields of `Image` yourself. The options also
have XMP, the size of the color planes, and the number of bits to store. With 10 bits, most photos are
5 to 10 % smaller at the same quality, even if the image has only 8. This needs a decoder that does not
round the samples down before it turns them into RGB. This library and libavif do it right.

With a quality of 100, decoders get exactly the same pixels, and the same transparency. The file has
planes for green, blue and red then. If the image has more than 10 bits, or if the options ask for
smaller color planes or fewer bits, something still gets lost. `options.lossless` gives an error
instead.

If an image has 8 bits and the options ask for 10, the planes hold brightness and differences between
the colors instead (YCgCo-Re), and still nothing gets lost. This makes screenshots about 15 % smaller,
but not photos. Some programs cannot open such files, for example if they always ask libavif for 16
bits.

How AVIF files store AV2 is not final, see [What works](status.md#decoding-images).

### Encoding videos

A video needs frames that consist of planes:

```rust
use av2_tracer::{ChromaLayout, ColorInfo, Encoder, EncoderSettings, Frame, IvfWriter};

let mut settings = EncoderSettings::default();
settings.quantizer = 90; // From 1 to 255. Smaller numbers look better and need more data.
let mut encoder = Encoder::new(settings)?;
let mut writer = IvfWriter::new(file, 1920, 1080, (24, 1))?;
for [y, u, v] in pictures {
    let layout = ChromaLayout::Yuv420;
    let frame = Frame::new(1920, 1080, 8, layout, ColorInfo::default(), &[&y, &u, &v])?;
    for packet in encoder.encode(&frame)? {
        writer.write(&packet.data)?;
    }
}
for packet in encoder.finish()? {
    writer.write(&packet.data)?;
}
writer.finish()?;
```

`packet.frame` is the frame that a decoder gets from the packet. Most packets come some frames later,
because the encoder works on groups of 16 frames and looks at what follows. `encoder.progress()` counts
the frames that are ready, and `packet.contents` tells how much data each of them needs.

Players can only start at key frames, which are stored as pictures of their own. They need much more
data than the frames that are predicted from others, so there is only one at the start of each scene,
and in long scenes one every 240 frames. `settings.key_distance` changes that.

**The quantizer** is the one of AV2, with the same range for 8 and 10 bits. Its steps are not those of
AV1: the size of the errors doubles with every 24 more, everywhere on the scale. So smaller numbers lose
less than the same ones do with av1-tracer, and those from 125 on lose more:

| AV2 | 50 | 75 | 100 | 125 | 150 | 175 | 200 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| The same step in AV1 | 13 | 36 | 81 | 129 | 171 | 210 | 247 |

Videos have 10 bits per sample, even if the frames have only 8, because less is lost by rounding. If a
player needs 8 bits, set `settings.bit_depth`. `Frame::with_bit_depth` converts single frames.

A video says with a few numbers what its colors mean. `Frame::new` gets them as a `ColorInfo`, such as
`ColorInfo::HDR`, which is BT.2020 with PQ. `.y4m` files do not have them, so set them if they are not
BT.709:

```text
av2enc --primaries bt2020 --transfer pq --matrix bt2020nc --chroma topleft input.y4m output.ivf
```

The names are those of FFmpeg, and the numbers of ITU-T H.273 work too.

## Speed

`EncoderSettings::speed` and `avif::EncodeOptions::speed` are numbers from 0 to 9. With 0, files get as
small as possible. Each step needs less time, and a bit more data for the same quality. The default is 2.
The last tables in [Speed and size of the encoder](encoder-benchmarks.md) show the difference.

## Threads

By default, the encoder and the decoder have one thread per CPU core. `EncoderSettings::threads`,
`avif::EncodeOptions::threads` and `Decoder::set_threads` change that. The result does not depend on it.
Use 1 if your program already works on several files at once.

The encoder works on several rows of blocks with 64x64 samples at the same time, and for videos also on
several frames. So only small images cannot make use of many cores. In the decoder, one thread reads
the data of each tile while others draw the blocks, so videos without tiles cannot make use of many
cores.

## Examples

The first one writes the frames of a video as raw samples, one plane after the other. The second turns
an AVIF image into a PPM file, or a PAM file if it has transparency. The last two encode: one turns a
PPM, PGM or PAM file into an AVIF image, and the other makes a video from a `.y4m` file, which holds
raw frames.

```
cargo run --release --example av2dec -- input.ivf output.yuv
cargo run --release --example avif2ppm -- input.avif output.ppm
cargo run --release --example ppm2avif -- --quality 70 input.ppm output.avif
cargo run --release --example av2enc -- --quantizer 90 --speed 4 input.y4m output.ivf
```

The programs that encode have the same options as those of av1-tracer, as far as AV2 and this encoder
have the same features. They show how far they are, and how large the result is. With `--quiet`, there is
only one line at the end, and `--help` explains all options. Without a terminal, there are no colors and
no line that changes. A program that can show both gets them if it sets `AV2_TRACER_TERMINAL=1`.

All programs show their version with `--version`.
