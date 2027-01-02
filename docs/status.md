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

Each scene starts with a key frame, which is stored as a picture of its own. There is another one after
240 frames. The others are encoded in groups of 16: first the last frame of a group, then the one in
the middle, and so on. So most frames are predicted from both sides. Groups start and end together with
fades, so some of them have fewer frames, or up to 32.

- Blocks with 8x8 to 64x64 samples come from one place in another frame, or from the average of two.
  The encoder looks for them in up to six frames, with a precision of a quarter of a sample and three
  filters for places between the samples.
- Blocks can take the vectors of others nearby, or say how theirs are different. For two frames, one
  difference can be enough.
- The more other frames are predicted from a part of a frame, the more bits it gets. The encoder looks
  16 frames beyond the end of a group for this.
- Key frames and the last frames of groups lose most of their noise. The encoder mixes them with the
  frames around them, as far as these show the same things.
- A frame that looks the same as the one before is shown again, which needs only a few bytes.
- Screens with much text have the tools for letters that pictures have, see below. In the frames after
  a key frame, these are only the palettes.
- In HDR (PQ and HLG), errors count more in bright areas, where these have few levels. How precise the
  colors are depends on how well people see changes of each color.

This is missing in videos so far:

- Most special tools of AV2 for motion, such as warps, masks, optical flow and interpolated frames. In
  this encoder, those that were tried saved less than 0.2 %.
- What av1-tracer also has: blocks with 128x128 samples, film grain, a target for the bitrate, and
  metadata for HDR.

For key frames and pictures, the encoder has most of what AV2 offers:

- Blocks from 4x4 to 64x64 samples in all shapes, where the color planes have blocks of their own
- All directions and smooth modes, farther lines, and color that is predicted from luma
- All kinds of transforms with up to 64x64 samples, secondary transforms, and levels that depend on
  those before them
- More bits for smooth and dark areas, where people see errors best, and fewer for texture. The same
  goes for coarse structures and fine details, which have different steps between their levels
  (quantizer matrices, only for pictures)
- Palettes, and copies of letters, icons and other shapes that repeat. The encoder finds out by itself
  which frames need them. If the color planes are smaller (4:2:0 and 4:2:2), only luma has them.
- Deblocking, CDEF, and loop restoration with Wiener filters. Videos also have CCSO and the guided
  detail filter, which improve the PSNR, but do not make pictures look better.
- [Speed levels](encoder-benchmarks.md) and threads

The reference decoder gets exactly the frames that the encoder expects from its videos, in all layouts,
with all speeds and many sizes, and libavif reads its images with everything in them.
