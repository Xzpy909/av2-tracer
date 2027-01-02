//! Chooses how the differences between a block and its prediction are transformed.

use super::estimate::{cost_of_coefficients, cost_of_visible, energy, visible_energy};
use super::levels::Task;
use super::{estimate, lossless, samples, secondary, PlaneScale, Search};
use crate::block::{Mode, TxClass, TxSize, TxType};
use crate::encode::symbol::bits_of;
use crate::encode::transform::{transform, transform_lossless};
use crate::tile::{
    copy_type_context, diagonal_order, long_types, Block, Coefficients, Contexts, Order, Tile,
    TypeChoice,
};
use crate::transform::{secondary_limit, Secondary};

/// Puts the differences between the source and the prediction in a plane into `whole`.
fn subtract(tile: &mut Tile<Search>, plane: usize, place: (usize, usize), size: TxSize) {
    let search = &mut tile.symbols;
    let (x, y) = (4 * place.0, 4 * place.1);
    let (width, height) = (size.width(), size.height());
    let [source, predicted] = [&search.source[plane], &tile.output.planes[plane]]
        .map(|grid| (grid.tail(y, x), grid.stride()));
    estimate::subtract(source, predicted, width, &mut search.whole[..width * height]);
}

/// The bits for whether there are coefficients, first for no and then for yes.
fn bits_of_zero(tile: &Tile<Search>, plane: usize, contexts: &Contexts) -> [f32; 2] {
    let zero = &contexts.all_zero;
    let cdf = match plane {
        2 => &tile.cdfs.coeffs.v_txb_skip[zero.context],
        _ => &tile.cdfs.coeffs.txb_skip[zero.kind][zero.size][zero.context],
    };
    [bits_of(cdf, 1), bits_of(cdf, 0)]
}

/// A list of types with the bits that they take.
pub struct Types {
    pub list: [(TxType, f32); 8],
    pub count: usize,
    secondary: Option<SecondaryTypes>,
    /// For copies, the bits also depend on the number of coefficients. This has them for each
    /// context.
    by_count: Option<[[f32; 3]; 8]>,
    /// Whether differences that are not transformed have symbols of their own.
    has_samples: bool,
}

/// The secondary transforms of a block.
struct SecondaryTypes {
    mode: Mode,
    /// The bits for the number, for the set, and for the set if there are few of them.
    numbers: [f32; 4],
    sets: [f32; 7],
    sine_sets: [f32; 4],
}

impl Types {
    /// The types for a block that is a copy.
    fn for_copy(tile: &mut Tile<Search>, block: &Block, size: TxSize) -> Self {
        use TxType::*;
        const SMALL: [TxType; 5] = [DctDct, Identity, DctIdentity, IdentityDct, AdstAdst];
        let (short, long) = (size.inner_square(), size.outer_square());
        let mut kinds: Vec<TxType> = match (short, long) {
            (3.., 4) => vec![DctDct],
            (3, 3) => vec![DctDct, Identity],
            (_, 3 | 4) => long_types(true, size.width() > size.height()).to_vec(),
            _ => SMALL.to_vec(),
        };
        if short < 3 && long == 3 {
            kinds.extend(long_types(false, size.width() > size.height()));
        }
        let mut types = Types {
            list: [(DctDct, 0.0); 8],
            count: kinds.len(),
            secondary: None,
            by_count: Some([[0.0; 3]; 8]),
            has_samples: tile.sequence.transform.skip_coding,
        };
        let area = size.coded().width() * size.coded().height();
        // Numbers of coefficients that lead to each of the contexts
        let counts = [3, 1, area];
        // What was counted so far still matters afterwards.
        let counter = std::mem::take(&mut tile.symbols.counter);
        for (i, &kind) in kinds.iter().enumerate() {
            let bits = counts.map(|count| {
                tile.read_copy_type(block, size, count, kind);
                tile.symbols.counter.take()
            });
            types.list[i] = (kind, bits[0]);
            types.by_count.as_mut().expect("this is a copy")[i] = bits;
        }
        tile.symbols.counter = counter;
        types
    }

    pub fn new(tile: &Tile<Search>, block: &Block, size: TxSize) -> Self {
        let cdfs = &tile.cdfs.modes;
        let mut types = Types {
            list: [(TxType::DctDct, 0.0); 8],
            count: 0,
            secondary: None,
            by_count: None,
            has_samples: tile.sequence.transform.skip_coding && block.info.skip_coding,
        };
        let mut add = |kind: TxType, bits: f32| {
            types.list[types.count] = (kind, bits);
            types.count += 1;
        };
        if block.info.skip_coding {
            add(TxType::Identity, 0.0);
            return types;
        }
        match tile.type_choice(block, size) {
            TypeChoice::OnlyDct => add(TxType::DctDct, 0.0),
            TypeChoice::Long { square, is_wide, can_lack_dct } => {
                let choices: &[bool] = if can_lack_dct { &[true, false] } else { &[true] };
                for &has_dct in choices {
                    let bits = match can_lack_dct {
                        true => bits_of(&cdfs.is_long_side_dct[0], usize::from(has_dct)),
                        false => 0.0,
                    };
                    for (i, kind) in long_types(has_dct, is_wide).into_iter().enumerate() {
                        add(kind, bits + bits_of(&cdfs.intra_tx_type_long[square], i));
                    }
                }
            }
            TypeChoice::Listed { square, kinds, is_reduced } => {
                let count = if is_reduced { 2 } else { kinds.len() };
                for (i, &kind) in kinds[..count].iter().enumerate() {
                    let bits = match is_reduced {
                        true => bits_of(&cdfs.intra_tx_type_set2[square], i),
                        false => bits_of(&cdfs.intra_tx_type_set1[square], i),
                    };
                    add(TxType::ALL[usize::from(kind)], bits);
                }
            }
        }
        if tile.sequence.transform.intra_secondary && block.info.mode != Mode::Paeth {
            types.secondary = Some(SecondaryTypes {
                mode: tile.mode_for_transforms(block, size),
                numbers: std::array::from_fn(|i| {
                    bits_of(&cdfs.sec_tx_type[0][size.inner_square()], i)
                }),
                sets: std::array::from_fn(|i| bits_of(&cdfs.most_probable_stx_set, i)),
                sine_sets: std::array::from_fn(|i| bits_of(&cdfs.most_probable_stx_set_adst, i)),
            });
        }
        types
    }
}

/// A primary and maybe a secondary transform.
#[derive(Clone, Copy)]
struct Choice {
    /// The number of the type in the list.
    number: usize,
    secondary: Option<(usize, usize)>,
    /// The bits for all of this.
    bits: f32,
    estimate: f32,
}

/// Finds the best coefficients for a luma transform whose prediction is in the plane.
pub fn choose_luma(tile: &mut Tile<Search>, block: &Block, place: (usize, usize), size: TxSize) {
    subtract(tile, 0, place, size);
    if block.lossless {
        set_lossless(tile, block, 0, place, size);
        return;
    }
    let contexts = tile.contexts(block, 0, place, size);
    let zero_bits = bits_of_zero(tile, 0, &contexts);
    let types = match block.info.has_motion() {
        true => Types::for_copy(tile, block, size),
        false => Types::new(tile, block, size),
    };
    let has_states = tile.header.quantization.trellis;
    let search = &mut tile.symbols;
    let lost = search.shrink(size, 0);
    let count = search.effort.types;
    let output = Some(&mut tile.coefficients[0]);
    let costs = choose_type(search, &types, size, &contexts, zero_bits, has_states, count, output);
    search.error_cost += lost + costs.errors;
    if cfg!(debug_assertions) {
        search.expect_bits(costs, has_states.then(|| tile.coefficients[0].count));
    }
}

/// What the best levels of a transform cost.
#[derive(Clone, Copy)]
pub struct Costs {
    /// The sum of the bits and of what the errors are worth.
    pub all: f32,
    /// Only what the errors are worth.
    pub errors: f32,
}

/// How much people see of the sum of the squares of some coefficients.
fn visible_share(coefficients: &[f32], matrix: Option<&[f32]>) -> f32 {
    let energy = energy(coefficients);
    match matrix {
        Some(_) if energy > 0.0 => visible_energy(coefficients, matrix) / energy,
        _ => 1.0,
    }
}

/// What gets lost if the first coefficients of a transform go through a secondary one.
struct Loss {
    /// The sum of the squares of the first coefficients.
    inside: f32,
    /// What people see of this sum, and of that for all other coefficients. These are always lost.
    visible_inside: f32,
    visible_outside: f32,
}

impl Loss {
    fn new(coefficients: &[f32], matrix: Option<&[f32]>, size: TxSize) -> Self {
        let width = size.coded().width();
        let side = secondary_side(size);
        let (mut inside, mut visible_inside) = (0.0, 0.0);
        for (i, row) in coefficients.chunks_exact(width).take(side).enumerate() {
            inside += energy(&row[..side]);
            let matrix = matrix.map(|matrix| &matrix[i * width..][..side]);
            visible_inside += visible_energy(&row[..side], matrix);
        }
        let visible_outside = (visible_energy(coefficients, matrix) - visible_inside).max(0.0);
        Loss { inside, visible_inside, visible_outside }
    }

    /// What people see of what is lost of the first coefficients, if `kept` is the sum of the
    /// squares after the secondary transform.
    fn visible(&self, kept: f32) -> f32 {
        match self.inside > 0.0 {
            true => (1.0 - kept / self.inside).clamp(0.0, 1.0) * self.visible_inside,
            false => 0.0,
        }
    }
}

/// Secondary transforms are for so many coefficients on each side.
fn secondary_side(size: TxSize) -> usize {
    match size.width().min(size.height()) >= 8 {
        true => 8,
        false => 4,
    }
}

/// A type is only tried for blocks with motion if it seems to cost less than so many times as much
/// as the best one.
const CLOSE: f32 = 1.15;

/// Finds the best type and levels for a luma transform of the differences in `shrunk`. This looks
/// closely at up to `count` types.
#[allow(clippy::too_many_arguments)]
pub fn choose_type(
    search: &mut Search,
    types: &Types,
    size: TxSize,
    contexts: &Contexts,
    zero_bits: [f32; 2],
    has_states: bool,
    count: usize,
    mut output: Option<&mut Coefficients>,
) -> Costs {
    let coded = size.coded();
    let area = coded.width() * coded.height();
    let scale = search.scales[0];
    let energy = energy(&search.shrunk[..area]);
    if let Some(output) = &mut output {
        output.count = 0;
        output.kind = TxType::DctDct;
        output.secondary = None;
    }
    let mut best = Costs { all: super::TOO_MUCH, errors: 0.0 };
    let mut share = 1.0;

    // Ranks the types first.
    const NO_CHOICE: Choice = Choice { number: 0, secondary: None, bits: 0.0, estimate: 0.0 };
    let mut choices = [NO_CHOICE; 8 + 2 * 21];
    let mut choice_count = 0;
    let is_large = size.width().min(size.height()) >= 8;
    let factor = scale.log_factor;
    for (number, &(kind, bits)) in types.list[..types.count].iter().enumerate() {
        let coefficients = &mut search.coefficients[number];
        transform(size, kind, &search.shrunk[..], &mut coefficients[..], &mut search.buffers);
        let matrix = search.matrix(0, size, kind);
        let coefficients = &search.coefficients[number];
        if number == 0 {
            // This one is a cosine transform, which knows best what people see.
            share = visible_share(&coefficients[..area], matrix);
            best.errors = share * energy * scale.weight;
            best.all = best.errors + zero_bits[0];
        }
        let own_factor = if matrix.is_none() { factor * share.sqrt() } else { factor };
        let estimate = cost_of_visible(&coefficients[..area], matrix, own_factor);
        choices[choice_count] = Choice { number, secondary: None, bits, estimate: estimate + bits };
        choice_count += 1;
        let Some(secondary) = &types.secondary else { continue };
        if !matches!(kind, TxType::DctDct | TxType::AdstAdst) {
            continue;
        }
        let loss = Loss::new(&coefficients[..area], matrix, size);
        let (side, width) = (secondary_side(size), coded.width());
        let rows = coefficients.chunks_exact(width).take(side).enumerate();
        let inside = rows.map(|(i, row)| {
            let matrix = matrix.map(|matrix| &matrix[i * width..][..side]);
            cost_of_visible(&row[..side], matrix, factor)
        });
        let outside = (loss.visible_outside * scale.weight).max(estimate - inside.sum::<f32>());
        // How the matrix scales the coefficients of the secondary transform
        let mut factors = [1.0; secondary::MAX_COUNT];
        if let Some(matrix) = matrix {
            let order = Order::new(coded, TxClass::TwoD);
            for (i, factor) in factors.iter_mut().enumerate().take(area) {
                *factor = matrix[order.position(i)];
            }
        }
        let sets = if is_large && kind == TxType::AdstAdst {
            &secondary.sine_sets[..]
        } else {
            &secondary.sets[..4]
        };
        for (set, &set_bits) in sets.iter().enumerate().take(search.effort.secondary_sets) {
            for number_of_kernel in 1..=3 {
                let bits = bits + secondary.numbers[number_of_kernel] + set_bits;
                let mode = secondary.mode;
                let kernel = Secondary { mode, set, number: number_of_kernel, kind }.kernel(size);
                let mut output = [0.0; secondary::MAX_COUNT];
                let kept = secondary::apply(&kernel, &coefficients[..], &mut output);
                let lost = loss.visible(kept) * scale.weight;
                let factors = matrix.map(|_| &factors[..kernel.count]);
                let estimate =
                    cost_of_visible(&output[..kernel.count], factors, factor) + lost + outside;
                let secondary = Some((set, number_of_kernel));
                choices[choice_count] =
                    Choice { number, secondary, bits, estimate: estimate + bits };
                choice_count += 1;
            }
        }
    }
    let count = count.min(choice_count);
    choices[..choice_count].sort_by(|a, b| a.estimate.total_cmp(&b.estimate));
    // For blocks with motion, the estimates are good enough to leave out some types.
    let highest = match types.by_count {
        Some(_) => CLOSE * choices[0].estimate,
        None => super::TOO_MUCH,
    };
    for choice in choices[..count].iter().take_while(|choice| choice.estimate <= highest) {
        let task = TypeTask { types, choice, size, contexts, zero_bits, has_states, share };
        if let Some(better) = choose_levels(search, &task, best.all, output.as_deref_mut()) {
            best = better;
        }
    }
    best
}

/// A type of transform whose levels are to be chosen.
struct TypeTask<'a> {
    types: &'a Types,
    choice: &'a Choice,
    size: TxSize,
    contexts: &'a Contexts,
    zero_bits: [f32; 2],
    has_states: bool,
    /// How much of the squared differences people see.
    share: f32,
}

/// Finds the best levels for a type of transform, if they cost less than `limit`, and puts them
/// into the output.
fn choose_levels(
    search: &mut Search,
    task: &TypeTask,
    limit: f32,
    output: Option<&mut Coefficients>,
) -> Option<Costs> {
    let &TypeTask { types, choice, size, contexts, zero_bits, has_states, share } = task;
    let coded = size.coded();
    let area = coded.width() * coded.height();
    let scale = search.scales[0];
    let kind = types.list[choice.number].0;
    let mut extra = [super::TOO_MUCH, choice.bits, choice.bits];
    let mut count_limit = 0;
    let mut lost = 0.0;
    let matrix = search.matrix(0, size, kind);
    let share = if matrix.is_some() { 1.0 } else { share };
    let scaled = &mut search.scaled[..area];
    let coefficients = &search.coefficients[choice.number][..area];
    if let Some((set, number)) = choice.secondary {
        let mode = types.secondary.as_ref().map_or(Mode::Dc, |secondary| secondary.mode);
        let kernel = Secondary { mode, set, number, kind }.kernel(size);
        let mut output = [0.0; secondary::MAX_COUNT];
        let loss = Loss::new(coefficients, matrix, size);
        let kept = secondary::apply(&kernel, coefficients, &mut output);
        lost = (loss.visible_outside + loss.visible(kept)) * scale.weight;
        secondary::apply_exactly(&kernel, coefficients, &mut output);
        let order = Order::new(coded, TxClass::TwoD);
        scaled.fill(0.0);
        for (i, &value) in output[..kernel.count].iter().enumerate() {
            let position = order.position(i);
            let factor = matrix.map_or(1.0, |matrix| matrix[position]);
            scaled[position] = value * factor * scale.inverse_step;
        }
    } else {
        match matrix {
            Some(matrix) => {
                for ((scaled, &value), factor) in scaled.iter_mut().zip(coefficients).zip(matrix) {
                    *scaled = value * factor * scale.inverse_step;
                }
            }
            None => {
                for (scaled, &value) in scaled.iter_mut().zip(coefficients) {
                    *scaled = value * scale.inverse_step;
                }
            }
        }
        if types.by_count.is_some() {
            extra[0] = choice.bits;
        } else if kind == TxType::DctDct {
            extra[0] = 0.0;
        }
        if let Some(secondary) = &types.secondary {
            if matches!(kind, TxType::DctDct | TxType::AdstAdst) {
                extra[1] += secondary.numbers[0];
                count_limit = secondary_limit(size, kind);
            }
        }
    }
    let is_sampled = types.has_samples && kind == TxType::Identity;
    let task = Task {
        coefficients: scaled,
        coded,
        class: kind.class(),
        plane: 0,
        is_copy: types.by_count.is_some(),
        has_states: has_states && kind.class() == TxClass::TwoD && !is_sampled,
        weight: scale.step_weight * share,
        size_context: contexts.all_zero.size,
        sign_context: contexts.dc_sign,
        extra,
        limit: count_limit,
    };
    let costs = &search.costs.as_ref().expect("the costs are known").0;
    let samples = samples::Task {
        values: scaled,
        size: coded,
        size_context: task.size_context,
        weight: task.weight,
    };
    let levels = if is_sampled {
        let levels = search.samples.choose(&samples, &costs.samples, &task.counts(costs));
        if levels.count == 0 {
            return None;
        }
        super::levels::Choice { cost: levels.cost + choice.bits, ..levels }
    } else {
        search.chooser.choose(&task, costs)?
    };
    let more_bits = types.by_count.map_or(0.0, |bits| {
        bits[choice.number][copy_type_context(size, levels.count)] - choice.bits
    });
    let all = levels.cost + zero_bits[1] + lost + more_bits;
    if all >= limit {
        return None;
    }
    let mut errors = 0.0;
    if let Some(output) = output {
        output.count = levels.count;
        output.kind = kind;
        output.secondary = choice.secondary;
        if is_sampled {
            search.samples.read(&samples, &mut output.values);
        } else {
            search.chooser.read(&task, &levels, &mut output.values);
        }
        errors = lost + cost_of_errors(&task, &output.values);
    }
    Some(Costs { all, errors })
}

/// What the errors of levels are worth.
fn cost_of_errors(task: &Task, levels: &[i32]) -> f32 {
    let unit = if task.has_states { 0.5 } else { 1.0 };
    let mut sums = [0.0f32; 4];
    for (values, levels) in task.coefficients.chunks_exact(4).zip(levels.chunks_exact(4)) {
        for i in 0..4 {
            let error = values[i] - levels[i] as f32 * unit;
            sums[i] += error * error;
        }
    }
    sums.iter().sum::<f32>() * task.weight
}

/// The number of ways to mix the color planes, with none.
const ROTATIONS: usize = 7;

/// The cosine and the sine of the angles by which decoders turn the color planes.
const ANGLES: [(f32, f32); ROTATIONS] = {
    const HALF: f32 = 0.5;
    const DIAGONAL: f32 = 181.0 / 256.0;
    const LARGE: f32 = 222.0 / 256.0;
    [
        (1.0, 0.0),
        (DIAGONAL, DIAGONAL),
        (LARGE, HALF),
        (HALF, LARGE),
        (DIAGONAL, -DIAGONAL),
        (LARGE, -HALF),
        (HALF, -LARGE),
    ]
};

/// What is known about a chroma transform before its coefficients are chosen.
struct ChromaFacts {
    size: TxSize,
    kind: TxType,
    size_context: usize,
    /// For U, and for V without and with coefficients in U: the bits for whether there are
    /// coefficients.
    zero_bits: [[f32; 2]; 3],
    /// The bits for each way to mix the planes, if that is possible.
    rotations: Option<[f32; ROTATIONS]>,
}

/// Chooses the levels of a color plane. The coefficients are in the list with this number, in
/// units of the step, and `weight` is the cost of a squared error of one step. Gives their number and
/// the cost.
fn choose_plane(
    search: &mut Search,
    facts: &ChromaFacts,
    (plane, list, weight): (usize, usize, f32),
    zero_bits: [f32; 2],
    extra: [f32; 3],
    output: Option<&mut Coefficients>,
) -> (usize, f32) {
    let coded = facts.size.coded();
    let area = coded.width() * coded.height();
    let coefficients = &search.coefficients[list][..area];
    let nothing = energy(coefficients) * weight;
    let task = Task {
        coefficients,
        coded,
        class: facts.kind.class(),
        plane,
        is_copy: false,
        has_states: false,
        weight,
        size_context: facts.size_context,
        sign_context: 0,
        extra,
        limit: 0,
    };
    let costs = search.costs.as_ref().expect("the costs are known");
    let choice = search.chooser.choose(&task, &costs.0);
    let choice = choice.filter(|choice| choice.cost + zero_bits[1] < nothing + zero_bits[0]);
    let count = choice.map_or(0, |choice| choice.count);
    if let Some(output) = output {
        output.count = count;
        output.kind = facts.kind;
        output.secondary = None;
        search.error_cost += match &choice {
            Some(choice) => {
                search.chooser.read(&task, choice, &mut output.values);
                cost_of_errors(&task, &output.values)
            }
            None => nothing,
        };
    }
    (count, choice.map_or(nothing + zero_bits[0], |choice| choice.cost + zero_bits[1]))
}

/// Chooses how to mix both color planes, and their levels. Their coefficients are in the first two
/// lists, in units of the step. Gives the way to mix them and the cost.
fn choose_planes(
    search: &mut Search,
    facts: &ChromaFacts,
    [mut output_u, output_v]: [Option<&mut Coefficients>; 2],
) -> (usize, f32) {
    let coded = facts.size.coded();
    let area = coded.width() * coded.height();
    let mut rotation = 0;
    if let Some(bits) = &facts.rotations {
        let mut lowest = super::TOO_MUCH;
        for (i, bits) in bits.iter().enumerate() {
            let first = if i > 0 { 2 } else { 0 };
            if i > 0 {
                rotate(search, area, i);
            }
            let scales = mix_scales([search.scales[1], search.scales[2]], i);
            let lists = search.coefficients[first..first + 2].iter().zip(scales);
            let costs = lists.map(|(values, scale)| {
                cost_of_coefficients(&values[..area], scale.log_factor / scale.inverse_step)
            });
            let estimate = costs.sum::<f32>() + bits;
            if estimate < lowest {
                (rotation, lowest) = (i, estimate);
            }
        }
        if rotation > 0 {
            rotate(search, area, rotation);
        }
    }
    let scales = [search.scales[1], search.scales[2]];
    if rotation > 0 {
        let [weight_u, weight_v] = mix_scales(scales, rotation).map(|scale| scale.step_weight);
        // This is not possible with a single coefficient in U.
        let bits = facts.rotations.map_or(0.0, |bits| bits[rotation]);
        let extra = [super::TOO_MUCH, bits, bits];
        let output = output_u.as_deref_mut();
        let error_cost = search.error_cost;
        let (count, cost_u) =
            choose_plane(search, facts, (1, 2, weight_u), facts.zero_bits[0], extra, output);
        if count > 0 {
            let plane = (2, 3, weight_v);
            let (_, cost_v) =
                choose_plane(search, facts, plane, facts.zero_bits[2], [0.0; 3], output_v);
            return (rotation, cost_u + cost_v);
        }
        search.error_cost = error_cost;
    }
    let bits = facts.rotations.map_or(0.0, |bits| bits[0]);
    let extra = [0.0, bits, bits];
    let [weight_u, weight_v] = scales.map(|scale| scale.step_weight);
    let (count, cost_u) =
        choose_plane(search, facts, (1, 0, weight_u), facts.zero_bits[0], extra, output_u);
    let zero_bits = facts.zero_bits[1 + usize::from(count > 0)];
    let (_, cost_v) = choose_plane(search, facts, (2, 1, weight_v), zero_bits, [0.0; 3], output_v);
    (0, cost_u + cost_v)
}

/// Mixes the first two lists of coefficients, and puts the result into the two lists after them.
fn rotate(search: &mut Search, area: usize, rotation: usize) {
    let step_ratio = search.scales[1].inverse_step / search.scales[2].inverse_step;
    let [u, v, turned_u, turned_v, ..] = &mut search.coefficients[..] else { return };
    let output = [&mut turned_u[..area], &mut turned_v[..area]];
    mix([&u[..area], &v[..area]], output, rotation, step_ratio);
}

/// Mixes the coefficients of the color planes, each in units of its step. `step_ratio` is the step of
/// V divided by that of U.
fn mix([u, v]: [&[f32]; 2], output: [&mut [f32]; 2], rotation: usize, step_ratio: f32) {
    let (cosine, sine) = ANGLES[rotation];
    let (from_v, from_u) = (sine * step_ratio, sine / step_ratio);
    let [turned_u, turned_v] = output;
    for ((turned_u, turned_v), (&u, &v)) in turned_u.iter_mut().zip(turned_v).zip(u.iter().zip(v)) {
        *turned_u = u * cosine + v * from_v;
        *turned_v = v * cosine - u * from_u;
    }
}

/// Finds out how errors count after the color planes have been mixed, given how they count in U and V.
fn mix_scales([u, v]: [PlaneScale; 2], rotation: usize) -> [PlaneScale; 2] {
    let (_, sine) = ANGLES[rotation];
    [(u, v), (v, u)].map(|(own, other)| {
        // Each error is spread over both color planes.
        let growth = 1.0 + sine * sine * (other.weight / own.weight - 1.0);
        PlaneScale {
            weight: growth * own.weight,
            step_weight: growth * own.step_weight,
            log_factor: growth.sqrt() * own.log_factor,
            ..own
        }
    })
}

/// Transforms the differences between the source and the prediction in a color plane. The result
/// has the step as its unit.
fn transform_chroma(
    tile: &mut Tile<Search>,
    plane: usize,
    place: (usize, usize),
    size: TxSize,
    kind: TxType,
    list: usize,
) {
    subtract(tile, plane, place, size);
    let search = &mut tile.symbols;
    let lost = search.shrink(size, plane);
    search.error_cost += lost;
    let output = &mut search.coefficients[list][..];
    transform(size, kind, &search.shrunk[..], output, &mut search.buffers);
    scale_chroma(search, plane, size, kind, list);
}

/// Changes the unit of coefficients to the step.
fn scale_chroma(search: &mut Search, plane: usize, size: TxSize, kind: TxType, list: usize) {
    let area = size.coded().width() * size.coded().height();
    let factor = search.scales[plane].inverse_step;
    let matrix = search.matrix(plane, size, kind);
    let values = search.coefficients[list][..area].iter_mut();
    match matrix {
        Some(matrix) => values.zip(matrix).for_each(|(value, own)| *value *= own * factor),
        None => values.for_each(|value| *value *= factor),
    }
}

/// The bits for each way to mix the color planes.
fn bits_of_rotations(tile: &Tile<Search>) -> [f32; ROTATIONS] {
    std::array::from_fn(|rotation| bits_of(&tile.cdfs.modes.cctx_type, rotation))
}

/// Estimates what the coefficients of a block of the color planes cost. They are in the first two
/// lists.
pub fn cost_of_chroma(tile: &mut Tile<Search>, size: TxSize) -> f32 {
    let size_context = (size.inner_square() + size.outer_square() + 1) >> 1;
    let cdfs = &tile.cdfs.coeffs;
    // There could be coefficients in one of the blocks around.
    let zero_u = &cdfs.txb_skip[0][size_context][7];
    let zero_v = [&cdfs.v_txb_skip[1], &cdfs.v_txb_skip[7]];
    let facts = ChromaFacts {
        size,
        kind: TxType::DctDct,
        size_context,
        zero_bits: [zero_u, zero_v[0], zero_v[1]].map(|cdf| [bits_of(cdf, 1), bits_of(cdf, 0)]),
        rotations: None,
    };
    for plane in 1..3 {
        scale_chroma(&mut tile.symbols, plane, size, TxType::DctDct, plane - 1);
    }
    choose_planes(&mut tile.symbols, &facts, [None, None]).1
}

/// Finds the best coefficients for a transform in one or both color planes.
pub fn choose_chroma(
    tile: &mut Tile<Search>,
    block: &Block,
    planes: &[usize],
    place: (usize, usize),
    size: TxSize,
) {
    tile.chroma_rotation = 0;
    if block.lossless {
        for &plane in planes {
            subtract(tile, plane, place, size);
            set_lossless(tile, block, plane, place, size);
        }
        return;
    }
    let kind = tile.chroma_transform_type(block, place, size);
    for (list, &plane) in planes.iter().enumerate() {
        transform_chroma(tile, plane, place, size, kind, list);
    }
    let first = tile.contexts(block, planes[0], place, size);
    let mut facts = ChromaFacts {
        size,
        kind,
        size_context: first.all_zero.size,
        zero_bits: [bits_of_zero(tile, planes[0], &first); 3],
        rotations: None,
    };
    let search = &mut tile.symbols;
    if let &[plane] = planes {
        let output = Some(&mut tile.coefficients[plane]);
        let weight = search.scales[plane].step_weight;
        choose_plane(search, &facts, (plane, 0, weight), facts.zero_bits[0], [0.0; 3], output);
        return;
    }
    for has_coefficients in [false, true] {
        tile.coefficients[1].count = usize::from(has_coefficients);
        let contexts = tile.contexts(block, 2, place, size);
        facts.zero_bits[1 + usize::from(has_coefficients)] = bits_of_zero(tile, 2, &contexts);
    }
    facts.rotations = Some(bits_of_rotations(tile));
    let [_, u, v] = &mut tile.coefficients;
    let (rotation, _) = choose_planes(&mut tile.symbols, &facts, [Some(u), Some(v)]);
    tile.chroma_rotation = rotation;
}

/// Sets the coefficients of a transform that loses nothing. The differences are in `whole`.
fn set_lossless(
    tile: &mut Tile<Search>,
    block: &Block,
    plane: usize,
    place: (usize, usize),
    size: TxSize,
) {
    let area = size.width() * size.height();
    let is_copy = block.info.has_motion();
    let kind = match (is_copy, plane) {
        (true, 0) if size == TxSize::T4X4 => lossless::choose_type(tile),
        (true, 0) => TxType::Identity,
        (true, _) => tile.chroma_transform_type(block, place, size),
        (false, _) if block.info.skip_coding => TxType::Identity,
        _ => TxType::DctDct,
    };
    let output: &mut Coefficients = &mut tile.coefficients[plane];
    let values = &mut output.values[..area];
    let differences = &tile.symbols.whole[..area];
    values.iter_mut().zip(differences).for_each(|(value, &difference)| *value = difference as i32);
    let accumulate = if plane > 0 { block.accumulate_chroma } else { block.accumulate };
    lossless::undo_sums(values, size.width(), accumulate);
    if kind == TxType::DctDct {
        debug_assert_eq!(size, TxSize::T4X4);
        let differences = std::array::from_fn(|i| values[i]);
        values.copy_from_slice(&transform_lossless(&differences));
    }
    let is_there = |&i: &usize| values[usize::from(diagonal_order(size)[i])] != 0;
    let is_sampled = kind == TxType::Identity && plane == 0;
    // Samples go from the first one to the end, and coefficients from the start to the last one.
    output.count = match is_sampled {
        true => (0..area).find(is_there).map_or(0, |first| area - first),
        false => (0..area).rev().find(is_there).map_or(0, |last| last + 1),
    };
    output.kind = kind;
    output.secondary = None;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::transform::rotate_chroma;

    /// The color planes can have different steps, and errors in one of them can count more.
    #[test]
    fn mixed_color_planes() {
        const COUNT: usize = 4096;
        let mut random = Random::new(1);
        let steps = [300.0, 120.0];
        let scales = [(steps[0], 0.01), (steps[1], 0.2)].map(|(step, weight)| PlaneScale {
            inverse_step: 1.0 / step,
            weight,
            step_weight: weight * step * step,
            ..Default::default()
        });
        let source = [0; 2].map(|_| {
            let sample = |_| random.below(4001) as f32 - 2000.0;
            (0..COUNT).map(sample).collect::<Vec<_>>()
        });
        let values = [0, 1].map(|i| {
            let scaled = source[i].iter().map(|value| value / steps[i]);
            scaled.collect::<Vec<_>>()
        });
        for rotation in 1..ROTATIONS {
            let [mut u, mut v] = [(); 2].map(|_| vec![0.0; COUNT]);
            let step_ratio = steps[1] / steps[0];
            mix([&values[0], &values[1]], [&mut u, &mut v], rotation, step_ratio);
            // What the levels lose, and what decoders make of them
            let mut expected = 0.0;
            let mixed = mix_scales(scales, rotation);
            for (values, scale) in [&mut u, &mut v].into_iter().zip(mixed) {
                for value in values.iter_mut() {
                    expected += (*value - value.round()).powi(2) * scale.step_weight;
                    *value = value.round();
                }
            }
            let [mut u, mut v]: [Vec<i32>; 2] = [(u, steps[0]), (v, steps[1])]
                .map(|(levels, step)| levels.iter().map(|level| (level * step) as i32).collect());
            rotate_chroma(rotation, 10, &mut u, &mut v);
            let mut cost = 0.0;
            for ((decoded, source), scale) in [u, v].iter().zip(&source).zip(scales) {
                for (&decoded, source) in decoded.iter().zip(source) {
                    cost += (decoded as f32 - source).powi(2) * scale.weight;
                }
            }
            assert!((cost / expected - 1.0).abs() < 0.05, "{rotation}: {cost} and {expected}");
        }
    }
}
