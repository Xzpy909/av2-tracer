# Changes

[What the numbers mean](docs/development.md#versions)

## Unreleased

- Encodes AVIF images with `avif::encode`: gray or in color, with transparency, ICC profile, Exif and
  XMP, and also without any loss. `ppm2avif` does it on the command line.
- Encodes videos with `Encoder` and `IvfWriter`, and with `av2enc` on the command line. Most frames are
  predicted from those before and after them, so packets come up to 17 frames later.
- Speed levels from 0 to 9 for the encoder (`--speed`, `EncoderSettings::speed`, `EncodeOptions::speed`)
- The encoder uses all processor cores
- Photos from the encoder need about a third less data than at first, with the same quality
- The encoder spends more bits where people see errors best, such as smooth areas, and fewer on texture.
  Photos that look the same are smaller now.
- Screenshots and drawings need about a third of the data, because the encoder has palettes and copies
  letters and other shapes that repeat. Without loss, they are less than half as large.
- Fixed errors in the decoder with some very narrow or flat videos
- Videos decode about 1.6 times as fast on processors with AVX2. The decoder now also uses several
  threads (`Decoder::set_threads`, `av2dec --threads`): with 4 of them, it is about 2.4 times as fast.
- All programs have `--version`
