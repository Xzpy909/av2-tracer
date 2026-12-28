# What works

av2-tracer is still in development.

## Decoding videos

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

Every pixel is the same as with the reference software in 650 test videos made for this project.
Damaged files give errors, and never a panic.

## Decoding images

AVIF images whose pictures are compressed with AV2:

- Transparency, ICC profiles, Exif and XMP
- Images made of tiles, and images that are cropped, turned or flipped
- Images with several layers, of which the best one is shown
- Animations
- RGB samples with 8 or 10 bits

**AVIF with AV2 is experimental**, because the AVIF specification does not say yet how to store AV2.
The decoder reads the files that [libavif](https://github.com/AOMediaCodec/libavif) writes, whose
support for AV2 is experimental too. It also accepts the configuration of the
[draft for AV2 in MP4 files](https://github.com/AOMediaCodec/av2-isobmff). If the final format is
different, such files may no longer work. This also goes for the files that the encoder writes, so keep
the originals.

Gain maps, overlays, grids of grids, and transparency that is a layer of the AV2 video are not
supported. AVIF images with AV1 are refused:
[av1-tracer](https://github.com/Xzpy909/av1-tracer) decodes them.

## Encoding

- AVIF images with 8 or 10 bits: gray or in color, with transparency, ICC profile, Exif and XMP, and
  also without any loss
- Videos with 8 or 10 bits, in all chroma layouts

The encoder is new. It only makes key frames, and knows few of the ways in which AV2 can save data yet:
square blocks with up to 16x16 samples, their simple predictions, and one kind of transform. So its
files are much larger than those of the reference encoder with the same quality, and videos are larger
still, because each frame is stored as if it was a picture of its own.

The reference decoder gets exactly the frames that the encoder expects from its videos, in all layouts
and many sizes, and libavif reads its images with everything in them.
