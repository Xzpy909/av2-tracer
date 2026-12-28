//! Decides when to show frames that are not shown at once.

use crate::frame::Frame;
use crate::header::Slots;
use std::sync::Arc;

impl Slots {
    /// The frames that are still to be shown, as their orders and slots.
    fn waiting(&self) -> impl Iterator<Item = (i32, usize)> + '_ {
        self.slots.iter().enumerate().filter_map(|(i, slot)| {
            let slot = slot.as_ref().filter(|slot| slot.is_waiting)?;
            Some((slot.order?, i))
        })
    }

    pub fn is_waiting(&self, index: usize) -> bool {
        self.waiting().any(|(_, other)| other == index)
    }

    /// Shows the frame of a slot, which can be in other slots too.
    fn show(&mut self, index: usize, shown: &mut Vec<Frame>) {
        let Some(frame) = self.slots[index].as_ref().map(|slot| slot.frame.clone()) else { return };
        for slot in self.slots.iter_mut().flatten() {
            slot.is_waiting &= !Arc::ptr_eq(&slot.frame, &frame);
        }
        shown.push(Frame { picture: frame.picture.clone() });
    }

    /// Shows all waiting frames that come before `order`, or simply all of them.
    pub fn show_before(&mut self, order: Option<i32>, shown: &mut Vec<Frame>) {
        while let Some((first, index)) = self.waiting().min() {
            if order.is_some_and(|order| first >= order) {
                break;
            }
            self.show(index, shown);
        }
    }

    /// Shows the waiting frames that directly follow `order`.
    pub fn show_after(&mut self, order: i32, shown: &mut Vec<Frame>) {
        for next in (order.saturating_add(1)..).take(Self::COUNT) {
            let found = shown.len();
            loop {
                let index = self.waiting().find(|&(order, _)| order == next).map(|(_, i)| i);
                let Some(index) = index else { break };
                self.show(index, shown);
            }
            if shown.len() == found {
                break;
            }
        }
    }

    /// Shows the frame of a slot, and the waiting ones around it.
    pub fn show_with_others(&mut self, index: usize, shown: &mut Vec<Frame>) {
        let Some(order) = self.slots[index].as_ref().and_then(|slot| slot.order) else { return };
        self.show_before(Some(order), shown);
        self.show(index, shown);
        self.show_after(order, shown);
    }
}
