//! The probabilities that symbols of motion vectors start with, from the AV2 specification.

use crate::cdf::VectorCdfs;

#[rustfmt::skip]
pub(crate) static VECTORS: VectorCdfs = VectorCdfs {
    joint_shell_set: [31579, 25, 0],
    joint_shell0_class0: [4460, 12999, 22505, 30840, 38, 0],
    joint_shell0_class1: [21329, 30564, 32589, 32649, 32708, 50, 0],
    joint_shell1_class0: [7519, 18907, 25563, 29875, 31983, 27, 0],
    joint_shell1_class1: [24250, 31806, 32676, 32722, 32732, 50, 0],
    joint_shell3_class0: [8680, 13723, 18208, 22686, 26722, 30020, 5, 0],
    joint_shell3_class1: [19978, 30160, 32564, 32732, 32736, 32740, 1, 0],
    joint_shell4_class0: [4324, 15300, 23690, 28697, 31282, 32359, 1, 0],
    joint_shell4_class1: [19707, 28414, 31240, 31648, 32692, 32717, 32721, 25, 0],
    joint_shell5_class0: [7497, 17301, 23848, 27438, 29395, 30879, 32003, 31, 0],
    joint_shell5_class1: [18469, 27427, 31562, 32652, 32724, 32728, 32732, 31, 0],
    joint_shell6_class0: [10667, 20239, 25883, 29670, 31400, 32153, 32579, 0, 0],
    joint_shell6_class1: [17810, 25196, 29372, 31953, 32564, 32720, 32724, 55, 0],
    joint_shell_last_two_classes: [16384, 0, 0],
    shell_offset_low_class: [[14587, 36, 0], [20966, 75, 0]],
    shell_offset_class2: [13189, 0, 0],
    shell_offset_other_class: [
        [17943, 93, 0], [18934, 93, 0], [18928, 93, 0], [18696, 93, 0], [19044, 93, 0],
        [20362, 93, 0], [20426, 93, 0], [22563, 93, 0], [22190, 93, 0], [23458, 90, 0],
        [26227, 2, 0], [30765, 50, 0], [16384, 0, 0], [16384, 0, 0], [16384, 0, 0], [16384, 0, 0],
    ],
    col_mv_greater: [[5663, 25, 0], [4856, 90, 0]],
    col_mv_index: [[13445, 1, 0], [13541, 1, 0], [14045, 1, 0], [12888, 31, 0]],
};
