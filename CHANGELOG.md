# Changes

[What the numbers mean](docs/development.md#versions)

## Unreleased

- Encodes AVIF images with `avif::encode`: gray or in color, with transparency, ICC profile, Exif and
  XMP, and also without any loss. `ppm2avif` does it on the command line.
- Encodes videos of key frames with `Encoder` and `IvfWriter`, and with `av2enc` on the command line
- Faster decoding of videos with the guided detail filter, and a bit faster of all others
- All programs have `--version`
