# Changes

[What the numbers mean](docs/development.md#versions)

## Unreleased

## 0.1.0 "Ant" (2027-01-02)

The first version. Programs that were built before it also say 0.1.0, but without a codename.

- Decodes AV2 videos in IVF and OBU files, with 8 or 10 bits, in all chroma layouts and with all coding
  tools of the specification (`Decoder`, `av2dec`). It uses several threads (`Decoder::set_threads`,
  `--threads`), and AVX2 if the processor has it.
- Decodes and encodes AVIF images: gray or in color, with transparency, ICC profile, Exif and XMP, and
  also without any loss (`avif::decode`, `avif::encode`, `avif2ppm`, `ppm2avif`)
- Encodes videos with a constant quality (`Encoder`, `IvfWriter`, `av2enc`). Most frames are predicted
  from those before and after them, so packets come many frames later. New scenes start with key frames,
  and frames that repeat need only a few bytes.
- Speed levels from 0 to 9 for the encoder (`--speed`, `EncoderSettings::speed`, `EncodeOptions::speed`).
  It uses all processor cores, and works on several frames of a video at once.
- The encoder spends more bits where people see errors best, such as in smooth areas and at weak dark
  lines, and fewer on texture.
- It finds out by itself which pictures and videos show a screen or a drawing. They are much smaller with
  palettes, and with copies of letters and other shapes that repeat.
- HDR videos need less data if the encoder knows what their colors mean
  (`av2enc --primaries bt2020 --transfer pq --matrix bt2020nc`)
- All programs have `--version`
