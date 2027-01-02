//! Decodes and encodes AVIF images: files that hold pictures compressed with AV2.
//!
//! ```
//! use av2_tracer::avif::{self, Pixels};
//!
//! # let file = include_bytes!("../../tests/data/photo.avif");
//! let image = avif::decode(file)?;
//! println!("{} x {}, {} channels", image.width, image.height, image.channels);
//! match image.pixels {
//!     Pixels::U8(samples) => println!("the first sample is {}", samples[0]),
//!     Pixels::U16(samples) => println!("the first of {} bits is {}", image.bit_depth, samples[0]),
//! }
//! # Ok::<(), av2_tracer::DecodeError>(())
//! ```
//!
//! [`Animation`] decodes animated images, and [`encode`] makes files.
//!
//! **This is experimental.** The AVIF specification does not say yet how to store AV2. The files are
//! like those of libavif, whose support for AV2 is experimental too. If the specification chooses
//! something else, this will change, and other programs may not open the files from now.

mod animation;
mod av2;
mod boxes;
pub(crate) mod color;
mod encode;
mod from_rgb;
mod raster;
mod write;

use crate::decoder::{read_info as read_stream_info, Decoder};
use crate::error::{DecodeError, Result};
use crate::frame::{Frame, Picture};
use crate::grid::Grid as Samples;
use crate::header::{ChromaLayout, ColorInfo, FrameSize, StreamInfo};
use av2::has_sequence_header;
use boxes::{Colors, Item, Kind, Meta, Property, Reader, Transform};
use color::Alpha;
use raster::{Raster, Sample};

pub use crate::encode::{ImageFormat, ImageProgress};
pub use animation::{Animation, AnimationFrame, Frames};
pub use encode::{encode, encode_with_progress, EncodeOptions};

/// Settings for [`decode_with`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Options {
    /// The largest number of pixels to accept, by default 2^28 (268 megapixels).
    ///
    /// The size is in the header, so a tiny damaged file can ask for a lot of memory.
    pub max_pixels: usize,
    /// Convert images with more than 8 bits per sample to 8 bits. Off by default.
    pub eight_bit: bool,
    /// Rotate, flip and crop the image as the file says. On by default.
    pub apply_transforms: bool,
    /// How to enlarge the color planes, which are often smaller than the image.
    pub upsampling: Upsampling,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            max_pixels: 1 << 28,
            eight_bit: false,
            apply_transforms: true,
            upsampling: Upsampling::default(),
        }
    }
}

/// How to enlarge the color planes to the size of the image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Upsampling {
    /// Mixes the color samples around each pixel.
    #[default]
    Bilinear,
    /// Repeats the color samples. This is faster, but the edges of colored areas look like stairs.
    Nearest,
}

/// The samples of an [`Image`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pixels {
    /// For images with 8 bits per sample.
    U8(Vec<u8>),
    /// For images with 10 bits per sample. The largest value is 1023. To encode them, there can be
    /// up to 16 bits, and the largest value is `(1 << bit_depth) - 1`.
    U16(Vec<u16>),
}

/// An image that was decoded, or one to encode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    /// The width in pixels.
    pub width: u32,
    /// The height in pixels.
    pub height: u32,
    /// 3 for red, green and blue, or 4 if there is transparency (alpha) too. To encode an image, it
    /// can also be 1 for gray, or 2 for gray and alpha.
    pub channels: u32,
    /// The number of bits per sample.
    pub bit_depth: u32,
    /// The samples of each pixel follow each other, and so do the rows, without gaps.
    pub pixels: Pixels,
    /// Whether the colors are already multiplied by alpha.
    pub premultiplied_alpha: bool,
    /// The meaning of the colors. The pixels are RGB with these primaries and this transfer
    /// function. They are not converted to the colors of a screen.
    pub color: ColorInfo,
    /// The ICC color profile. If there is one, use it instead of `color`.
    pub icc_profile: Option<Vec<u8>>,
}

impl Image {
    /// An image to encode, with 8 bits per sample and the usual colors of screens (sRGB). `samples`
    /// has the channels of each pixel, row by row and without gaps.
    pub fn srgb(width: u32, height: u32, channels: u32, samples: Vec<u8>) -> Self {
        Image {
            width,
            height,
            channels,
            bit_depth: 8,
            pixels: Pixels::U8(samples),
            premultiplied_alpha: false,
            color: ColorInfo::SRGB,
            icc_profile: None,
        }
    }
}

/// What a file says about its image. This is known without decoding it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageInfo {
    /// The width in pixels, after rotating and cropping.
    pub width: u32,
    /// The height in pixels, after rotating and cropping.
    pub height: u32,
    /// The number of bits per sample.
    pub bit_depth: u32,
    /// Whether there is transparency.
    pub has_alpha: bool,
    /// Whether the file also holds an animation, which [`Animation`] decodes.
    pub is_animated: bool,
    /// The meaning of the colors, if the file says it outside of the AV2 data.
    pub color: Option<ColorInfo>,
    /// The ICC color profile.
    pub icc_profile: Option<Vec<u8>>,
}

/// Decodes the main image of a file. For animations this is usually the first frame.
pub fn decode(file: &[u8]) -> Result<Image, DecodeError> {
    decode_with(file, &Options::default())
}

/// Decodes the main image of a file with other settings.
pub fn decode_with(file: &[u8], options: &Options) -> Result<Image, DecodeError> {
    if let Some(meta) = find_meta(file)? {
        return MainImage::find(&meta)?.decode(options);
    }
    let animation = Animation::open_with(file, options)?;
    let first = animation.frames().next();
    Ok(first.ok_or(DecodeError::Invalid("the animation has no frames"))??.image)
}

/// Reads the size and other facts about the main image, without decoding it.
pub fn read_info(file: &[u8]) -> Result<ImageInfo, DecodeError> {
    let animation = Animation::open(file);
    let Some(meta) = find_meta(file)? else { return Ok(animation?.info()) };
    let is_animated = animation.is_ok_and(|animation| animation.frame_count() > 1);
    Ok(ImageInfo { is_animated, ..MainImage::find(&meta)?.info()? })
}

/// Reads the Exif data of the main image, such as the settings of the camera.
///
/// It begins with the letters `II` or `MM`, as programs for Exif data expect it. Ignore the
/// orientation in it: AVIF files store that somewhere else, and [`decode`] has already applied it.
pub fn read_exif(file: &[u8]) -> Result<Option<Vec<u8>>, DecodeError> {
    let Some(meta) = find_meta(file)? else { return Ok(None) };
    let Some(item) = find_description(&meta, |item| &item.kind == b"Exif") else {
        return Ok(None);
    };
    let data = meta.data(item)?;
    let mut r = Reader::new(&data);
    let skipped = r.u32()?;
    r.bytes(skipped as usize)?;
    Ok(Some(r.rest().to_vec()))
}

/// Reads the XMP data of the main image, which is XML text.
pub fn read_xmp(file: &[u8]) -> Result<Option<Vec<u8>>, DecodeError> {
    let Some(meta) = find_meta(file)? else { return Ok(None) };
    let is_xmp = |item: &Item| &item.kind == b"mime" && item.content_type == b"application/rdf+xml";
    let item = find_description(&meta, is_xmp);
    item.map(|item| Ok(meta.data(item)?.into_owned())).transpose()
}

/// Finds metadata that belongs to the main image.
fn find_description<'m, 'a>(
    meta: &'m Meta<'a>,
    is_wanted: impl Fn(&Item) -> bool,
) -> Option<&'m Item<'a>> {
    let mut items = meta.items().filter(|item| is_wanted(item));
    items.find(|item| meta.references(b"cdsc", item.id).contains(&meta.primary))
}

/// Finds a box at the outermost level of a file.
fn find_box<'a>(file: &'a [u8], wanted: &Kind) -> Result<Option<Reader<'a>>> {
    let mut r = Reader::new(file);
    if !matches!(r.next_box(), Ok((kind, _)) if &kind == b"ftyp") {
        return Err(DecodeError::Invalid("this is not an AVIF file"));
    }
    while !r.is_empty() {
        let (kind, content) = r.next_box()?;
        if &kind == wanted {
            return Ok(Some(content));
        }
    }
    Ok(None)
}

/// Reads the list of images of a file. Files with nothing but an animation do not have one.
fn find_meta(file: &[u8]) -> Result<Option<Meta<'_>>> {
    find_box(file, b"meta")?.map_or(Ok(None), |content| Meta::parse(file, content))
}

/// The main image of a file, and what the file says about it.
struct MainImage<'m, 'a> {
    meta: &'m Meta<'a>,
    /// The image itself.
    item: &'m Item<'a>,
    /// Images that only stand for another one with other properties, from the outside to the inside.
    /// The last one is `item`.
    chain: Vec<&'m Item<'a>>,
}

impl<'m, 'a> MainImage<'m, 'a> {
    fn find(meta: &'m Meta<'a>) -> Result<Self> {
        /// More would hardly make sense.
        const MAX_CHAIN: usize = 5;
        let mut item = meta.item(meta.primary)?;
        let mut chain = vec![item];
        while &item.kind == b"iden" {
            let &[source] = meta.references(b"dimg", item.id) else {
                return Err(DecodeError::Invalid("a derived image needs exactly one source"));
            };
            item = meta.item(source)?;
            chain.push(item);
            if chain.len() > MAX_CHAIN {
                return Err(DecodeError::Unsupported("images derived from each other many times"));
            }
        }
        for item in &chain {
            meta.check_properties(item)?;
        }
        Ok(MainImage { meta, item, chain })
    }

    /// All properties of the image. The outer images come first.
    fn properties(&self) -> impl Iterator<Item = &'m Property<'a>> + '_ {
        self.chain.iter().flat_map(|item| self.meta.properties(item))
    }

    /// The first tile, or the image itself if there are no tiles.
    fn first_tile(&self) -> Result<&'m Item<'a>> {
        match (&self.item.kind, self.meta.references(b"dimg", self.item.id)) {
            (b"grid", &[first, ..]) => self.meta.item(first),
            _ => Ok(self.item),
        }
    }

    /// The color information for the image, or for its first tile.
    fn colors(&self) -> Result<(Option<ColorInfo>, Option<Vec<u8>>)> {
        let tile = self.first_tile()?;
        let properties = || self.properties().chain(self.meta.properties(tile));
        let numbers = properties().find_map(|property| match property {
            Property::Colors(Colors::Numbers(color)) => Some(*color),
            _ => None,
        });
        let profile = properties().find_map(|property| match property {
            Property::Colors(Colors::IccProfile(profile)) => Some(profile.to_vec()),
            _ => None,
        });
        Ok((numbers, profile))
    }

    /// Changes to the picture by all images of the chain, in the order in which they are applied.
    fn transforms(&self) -> impl Iterator<Item = &'m Transform> + '_ {
        self.transforms_of(&self.chain)
    }

    fn transforms_of<'c>(
        &self,
        chain: &'c [&'m Item<'a>],
    ) -> impl Iterator<Item = &'m Transform> + 'c {
        let meta = self.meta;
        let properties = chain.iter().rev().flat_map(|item| meta.properties(item));
        properties.filter_map(|property| match property {
            Property::Transform(transform) => Some(transform),
            _ => None,
        })
    }

    /// The width and height that the file tells, after all changes.
    fn size(&self) -> Result<(usize, usize)> {
        let sizes = self.chain.iter().map(|item| {
            self.meta.properties(item).find_map(|property| match property {
                &Property::Size(width, height) if width > 0 && height > 0 => Some((width, height)),
                _ => None,
            })
        });
        let size = sizes.enumerate().find_map(|(i, size)| Some((i, size?)));
        let (i, (width, height)) =
            size.ok_or(DecodeError::Invalid("the size of the image is missing"))?;
        // The size of a derived image already includes the changes to its source.
        let mut transforms = self.transforms_of(&self.chain[..=i]);
        transforms.try_fold((width as usize, height as usize), |(width, height), transform| {
            transform.new_size(width, height)
        })
    }

    /// The images that hold the transparency: one, or one for each tile.
    fn alpha(&self) -> Option<Layers<'m, 'a>> {
        let whole = self.chain.iter().find_map(|item| self.meta.alpha(item.id));
        if let Some(alpha) = whole {
            return self.meta.item(alpha).ok().map(Layers::Item);
        }
        if &self.item.kind != b"grid" {
            return None;
        }
        let tiles = self.meta.references(b"dimg", self.item.id);
        let alpha = |&tile: &u32| self.meta.item(self.meta.alpha(tile)?).ok();
        let tiles: Option<Vec<_>> = tiles.iter().map(alpha).collect();
        tiles.filter(|tiles| !tiles.is_empty()).map(Layers::Tiles)
    }

    fn info(&self) -> Result<ImageInfo> {
        let (width, height) = self.size()?;
        let (color, icc_profile) = self.colors()?;
        let StreamInfo { layout, bit_depth, .. } = stream_info(self.meta, self.first_tile()?)?;
        let bit_depth =
            color.map_or(bit_depth, |color| color::rgb_depth(layout, bit_depth, &color));
        Ok(ImageInfo {
            width: width as u32,
            height: height as u32,
            bit_depth: u32::from(bit_depth),
            has_alpha: self.alpha().is_some(),
            is_animated: false,
            color,
            icc_profile,
        })
    }

    fn decode(&self, options: &Options) -> Result<Image> {
        // The color planes and the alpha plane are independent, so the order does not matter.
        let frame = self.decode_item(self.item, options)?;
        let alpha = match self.alpha() {
            None => None,
            Some(Layers::Item(item)) => Some(self.decode_item(item, options)?),
            Some(Layers::Tiles(tiles)) => Some(self.decode_grid(self.item, &tiles, options)?),
        };
        let (color, icc_profile) = self.colors()?;
        let color = color.unwrap_or(frame.color());
        let transforms: Vec<_> = self.transforms().filter(|_| options.apply_transforms).collect();
        let premultiplied_alpha = self.is_premultiplied();
        let settings = Settings { color, icc_profile, transforms, premultiplied_alpha };
        finish(&frame, alpha.as_ref(), settings, options)
    }

    /// Whether the colors are already multiplied by the alpha image that belongs to them.
    fn is_premultiplied(&self) -> bool {
        self.chain.iter().any(|item| {
            let alpha = self.meta.alpha(item.id);
            alpha.is_some_and(|id| self.meta.references(b"prem", item.id).contains(&id))
        })
    }

    /// Decodes an image that is stored as AV2, or as a grid of such images.
    fn decode_item(&self, item: &Item, options: &Options) -> Result<Frame> {
        match &item.kind {
            kind if kind == &av2::IMAGE => {
                decode_av2(self.meta, item, &self.meta.data(item)?, options.max_pixels)
            }
            b"grid" => {
                let tiles = self.meta.references(b"dimg", item.id).iter();
                let tiles = tiles.map(|&id| self.meta.item(id)).collect::<Result<Vec<_>>>()?;
                self.decode_grid(item, &tiles, options)
            }
            b"av01" => Err(DecodeError::Unsupported("images that are compressed with AV1")),
            _ => Err(DecodeError::Unsupported("this kind of image")),
        }
    }

    /// Decodes tiles, and puts them together as `grid` says.
    fn decode_grid(
        &self,
        grid_item: &'m Item<'a>,
        tiles: &[&'m Item<'a>],
        options: &Options,
    ) -> Result<Frame> {
        self.meta.check_properties(grid_item)?;
        let data = self.meta.data(grid_item)?;
        let grid = Grid::parse(&data)?;
        if tiles.len() != grid.rows * grid.columns {
            return Err(DecodeError::Invalid("the image has a wrong number of tiles"));
        }
        if grid.width.saturating_mul(grid.height) > options.max_pixels {
            return Err(DecodeError::Unsupported("the image is larger than allowed"));
        }
        if tiles.iter().any(|tile| tile.kind != av2::IMAGE) {
            return Err(DecodeError::Unsupported("tiles that are not AV2 images"));
        }
        // libavif gives the transforms of the whole image to its tiles too, but they are only meant
        // once.
        let is_same =
            |tile: &&'m Item<'a>| self.transforms_of(&[*tile]).eq(self.transforms_of(&[grid_item]));
        let is_turned = |tile: &&'m Item<'a>| self.transforms_of(&[*tile]).next().is_some();
        if tiles.iter().any(|tile| is_turned(tile) && !is_same(tile)) {
            return Err(DecodeError::Unsupported("tiles that are turned"));
        }
        let mut whole: Option<Picture> = None;
        let mut tile_size = [0; 2];
        for (i, (tile, data)) in tiles.iter().zip(self.meta.tile_data(tiles)?).enumerate() {
            let tile = decode_av2(self.meta, tile, &data, options.max_pixels)?;
            let picture = &tile.picture;
            let shown = [tile.width(), tile.height()];
            let whole = match &mut whole {
                Some(whole) => whole,
                None => {
                    tile_size = shown;
                    grid.check_tile(&tile)?;
                    whole.insert(empty_picture(grid.width, grid.height, picture))
                }
            };
            if shown != tile_size
                || (tile.bit_depth(), tile.layout()) != (whole.bit_depth, whole.layout)
            {
                return Err(DecodeError::Invalid("the tiles of the image do not fit together"));
            }
            let (row, column) = (i / grid.columns, i % grid.columns);
            for (number, (plane, output)) in tile.planes().zip(&mut whole.planes).enumerate() {
                let (top, left) = (row * plane.height(), column * plane.width());
                let (width, height) = plane_size(grid.width, grid.height, whole.layout, number);
                let width = plane.width().min(width - left);
                for (y, samples) in (top..height).zip(plane.rows()) {
                    output.row_mut(y, left..left + width).copy_from_slice(&samples[..width]);
                }
            }
        }
        let whole = whole.ok_or(DecodeError::Invalid("the image has no tiles"))?;
        Ok(Frame::from_picture(whole))
    }
}

/// The width and height of a plane.
fn plane_size(width: usize, height: usize, layout: ChromaLayout, plane: usize) -> (usize, usize) {
    let (x, y) = if plane > 0 { layout.shifts() } else { (0, 0) };
    ((width + x) >> x, (height + y) >> y)
}

/// A picture of another size, with the same kind of samples.
fn empty_picture(width: usize, height: usize, other: &Picture) -> Picture {
    let layout = other.layout;
    let planes = (0..layout.planes()).map(|plane| {
        let (width, height) = plane_size(width, height, layout, plane);
        Samples::new(height, width, 0)
    });
    Picture {
        size: FrameSize::whole(width, height),
        bit_depth: other.bit_depth,
        layout,
        color: other.color,
        planes: planes.collect(),
    }
}

/// The images for the transparency.
enum Layers<'m, 'a> {
    Item(&'m Item<'a>),
    /// Tiles in the same places as those of the main image.
    Tiles(Vec<&'m Item<'a>>),
}

/// How tiles are put together.
struct Grid {
    rows: usize,
    columns: usize,
    /// The size of the whole image. The last tiles may go beyond it.
    width: usize,
    height: usize,
}

impl Grid {
    fn parse(data: &[u8]) -> Result<Self> {
        let mut r = Reader::new(data);
        if r.u8()? != 0 {
            return Err(DecodeError::Unsupported("the version of the grid"));
        }
        let size = if r.u8()? & 1 == 1 { 4 } else { 2 };
        let (rows, columns) = (usize::from(r.u8()?) + 1, usize::from(r.u8()?) + 1);
        let (width, height) = (r.number(size)? as usize, r.number(size)? as usize);
        if width == 0 || height == 0 {
            return Err(DecodeError::Invalid("the grid has no size"));
        }
        Ok(Grid { rows, columns, width, height })
    }

    /// Tiles have to cover the image, and no tile may be completely outside of it. Two tiles cannot
    /// share a color sample.
    fn check_tile(&self, tile: &Frame) -> Result<()> {
        let (shift_x, shift_y) = match tile.layout() {
            ChromaLayout::Monochrome => (0, 0),
            layout => layout.shifts(),
        };
        let fits = |count: usize, tile: usize, whole: usize, shift: usize| {
            let covers = tile * count >= whole && tile * (count - 1) < whole;
            covers && (count == 1 || tile >> shift << shift == tile)
        };
        if fits(self.columns, tile.width(), self.width, shift_x)
            && fits(self.rows, tile.height(), self.height, shift_y)
        {
            Ok(())
        } else {
            Err(DecodeError::Invalid("the tiles do not fit the size of the image"))
        }
    }
}

/// The headers that the file has outside of the data of an image.
fn known_headers<'a>(meta: &Meta<'a>, item: &Item<'a>) -> &'a [u8] {
    let config = meta.properties(item).find_map(|property| match property {
        Property::Av2Config(config) => Some(config.obus),
        _ => None,
    });
    config.unwrap_or_default()
}

/// Reads what the headers of an image say.
fn stream_info(meta: &Meta, item: &Item) -> Result<StreamInfo> {
    let headers = known_headers(meta, item);
    if has_sequence_header(headers) {
        return read_stream_info(headers);
    }
    read_stream_info(&meta.data(item)?)
}

/// Decodes the data of an image that is stored as AV2.
fn decode_av2(meta: &Meta, item: &Item, data: &[u8], max_pixels: usize) -> Result<Frame> {
    meta.check_properties(item)?;
    let mut decoder = Decoder::new();
    decoder.set_max_samples(max_pixels);
    decoder.set_image();
    if !has_sequence_header(data) {
        decoder.decode(known_headers(meta, item))?;
    }
    let mut frames = decoder.decode(data)?;
    frames.extend(decoder.finish());
    let layer = meta.properties(item).find_map(|property| match property {
        Property::Layer(layer) => Some(*layer),
        _ => None,
    });
    let frame = layer.unwrap_or_default().find(frames);
    frame.ok_or(DecodeError::Invalid("the image has no visible frame"))
}

/// What to do with a decoded frame.
struct Settings<'a> {
    color: ColorInfo,
    icc_profile: Option<Vec<u8>>,
    transforms: Vec<&'a Transform>,
    premultiplied_alpha: bool,
}

/// Makes an image from the decoded planes.
fn finish(
    frame: &Frame,
    alpha: Option<&Frame>,
    settings: Settings,
    options: &Options,
) -> Result<Image> {
    let depth = color::rgb_depth(frame.layout(), frame.bit_depth(), &settings.color);
    let bit_depth = if options.eight_bit { 8 } else { depth };
    let format = Format { bit_depth, upsampling: options.upsampling };
    if bit_depth == 8 {
        finish_with(frame, alpha, settings, format, Pixels::U8)
    } else {
        finish_with(frame, alpha, settings, format, Pixels::U16)
    }
}

struct Format {
    bit_depth: u8,
    upsampling: Upsampling,
}

fn finish_with<T: Sample>(
    frame: &Frame,
    alpha: Option<&Frame>,
    settings: Settings,
    format: Format,
    wrap: fn(Vec<T>) -> Pixels,
) -> Result<Image> {
    /// Images need one of each kind at most. Each one takes time.
    const MAX_TRANSFORMS: usize = 16;
    let Settings { color, icc_profile, transforms, premultiplied_alpha } = settings;
    if transforms.len() > MAX_TRANSFORMS {
        return Err(DecodeError::Unsupported("so many rotations and other changes"));
    }
    let alpha = alpha.map(Alpha::new).transpose()?;
    let mut raster: Raster<T> = color::to_rgb(frame, alpha, &color, &format)?;
    for transform in transforms {
        raster = raster.apply(transform)?;
    }
    Ok(Image {
        width: raster.width as u32,
        height: raster.height as u32,
        channels: raster.channels as u32,
        bit_depth: u32::from(format.bit_depth),
        pixels: wrap(raster.samples),
        premultiplied_alpha,
        color,
        icc_profile,
    })
}
