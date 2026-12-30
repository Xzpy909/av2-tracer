//! An AV2 video and AVIF image decoder and encoder in pure Rust, with no dependencies.
//!
//! [`Decoder`] takes the packets of a video and gives frames. For files that hold nothing but AV2,
//! such as `.ivf` and `.obu`, [`StreamReader`] finds the packets. [`Encoder`] makes packets, and
//! [`IvfWriter`] puts them into a file. The [`avif`] module decodes and encodes images.
//!
//! ```
//! use av2_tracer::{DecodeError, Decoder, StreamReader};
//!
//! fn print_frames(file: &[u8]) -> Result<(), DecodeError> {
//!     let mut decoder = Decoder::new();
//!     let mut frames = Vec::new();
//!     for packet in StreamReader::new(file)? {
//!         frames.extend(decoder.decode(packet?)?);
//!     }
//!     // Frames can be stored in another order than they are shown, so some come at the end.
//!     frames.extend(decoder.finish());
//!     for frame in &frames {
//!         println!("{}x{}, {} bits", frame.width(), frame.height(), frame.bit_depth());
//!         for plane in frame.planes() {
//!             for row in plane.rows() {
//!                 // `row` is a slice with the samples, as `u16` for all bit depths.
//!                 assert_eq!(row.len(), plane.width());
//!             }
//!         }
//!     }
//!     Ok(())
//! }
//! # print_frames(include_bytes!("../tests/data/intra.ivf")).unwrap();
//! ```
//!
//! Damaged files give errors, never a panic. After an error, decoding can go on with the next
//! packet.

pub mod avif;
mod bits;
mod block;
mod cdf;
mod decoder;
mod encode;
mod error;
mod filter;
mod frame;
mod grain;
mod grid;
mod header;
mod matrices;
mod motion;
mod obu;
mod output;
mod predict;
mod simd;
mod stream;
mod stream_decoder;
mod symbol;
mod tables;
mod threads;
mod tile;
mod tile_threads;
mod transform;
mod warp;

pub use decoder::{read_info, Decoder};
pub use encode::{EncodedFrame, Encoder, EncoderSettings, Packet, Progress};
pub use error::{DecodeError, EncodeError};
pub use frame::{Frame, Plane};
pub use header::{ChromaLayout, ChromaPosition, ColorInfo, StreamInfo};
pub use stream::{IvfWriter, StreamReader};
