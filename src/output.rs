//! Decides when to show frames that are not shown at once.

use crate::frame::{Frame, Picture};
use crate::header::{Grain, Slot, Slots};
use crate::threads::Threads;
use std::sync::Arc;

/// The frames to give out.
pub(crate) struct Shown {
    pub frames: Vec<Frame>,
    /// How many threads add film grain to a frame.
    pub threads: Threads,
}

impl Shown {
    pub fn add(&mut self, picture: &Arc<Picture>, grain: Option<&Grain>, version: u8) {
        self.frames.push(Frame::shown(picture, grain, version, self.threads));
    }
}

impl Slots {
    /// The frames that are still to be shown, as their places and slots.
    fn waiting(&self) -> impl Iterator<Item = (i64, usize)> + '_ {
        self.slots.iter().enumerate().filter_map(|(i, slot)| {
            let slot = slot.as_ref().filter(|slot| slot.is_waiting)?;
            slot.order.map(|_| (slot.place, i))
        })
    }

    pub fn is_waiting(&self, index: usize) -> bool {
        self.waiting().any(|(_, other)| other == index)
    }

    /// Shows the frame of a slot, which can be in other slots too.
    fn show(&mut self, index: usize, shown: &mut Shown) {
        let Some(Slot { frame, grain, .. }) = self.slots[index].clone() else { return };
        for slot in self.slots.iter_mut().flatten() {
            slot.is_waiting &= !Arc::ptr_eq(&slot.frame, &frame);
        }
        shown.add(&frame.picture, grain.as_ref(), frame.layer.version);
    }

    /// Shows all waiting frames that come before a place, or simply all of them.
    pub fn show_before(&mut self, place: Option<i64>, shown: &mut Shown) {
        while let Some((first, index)) = self.waiting().min() {
            if place.is_some_and(|place| first >= place) {
                break;
            }
            self.show(index, shown);
        }
    }

    /// Shows the waiting frames that directly follow a place.
    pub fn show_after(&mut self, place: i64, shown: &mut Shown) {
        for next in (place + 1..).take(Self::COUNT) {
            let found = shown.frames.len();
            loop {
                let index = self.waiting().find(|&(place, _)| place == next).map(|(_, i)| i);
                let Some(index) = index else { break };
                self.show(index, shown);
            }
            if shown.frames.len() == found {
                break;
            }
        }
    }

    /// Shows the frame of a slot, and the waiting ones around it.
    pub fn show_with_others(&mut self, index: usize, shown: &mut Shown) {
        let Some(slot) = self.slots[index].as_ref().filter(|slot| slot.order.is_some()) else {
            return;
        };
        let place = slot.place;
        self.show_before(Some(place), shown);
        self.show(index, shown);
        self.show_after(place, shown);
    }
}
