use std::collections::{BTreeSet, VecDeque};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use crate::{FragmentedVec, FragmentedVecIter, Rejoin};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// The lengths of the fragments, in index order.
fn layout<T, const G: usize>(v: &FragmentedVec<T, G>) -> Vec<usize> {
    v.slices().map(<[T]>::len).collect()
}

/// The fragment lengths of part `part` only.
fn part_layout<T, const G: usize>(v: &FragmentedVec<T, G>, part: usize) -> Vec<usize> {
    let range = v.part_range(part);
    let mut position = 0;
    let mut lengths = Vec::new();
    for slice in v.slices() {
        if position >= range.start && position < range.end {
            lengths.push(slice.len());
        }
        position += slice.len();
    }
    lengths
}

fn numbers<const G: usize>(len: usize) -> FragmentedVec<u64, G> {
    (0..len as u64).collect()
}

fn rejoin(min_age: u64, max_window: usize, budget: usize, sparsity: usize) -> Rejoin {
    Rejoin {
        min_age,
        max_window,
        budget,
        sparsity,
    }
}

/// Small deterministic xorshift generator.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn chance(&mut self, num: usize, den: usize) -> bool {
        self.below(den) < num
    }
}

/// Records, per value, how often it was dropped, and counts clones.
#[derive(Default)]
struct Registry {
    drops: Mutex<Vec<usize>>,
    clones: AtomicUsize,
}

impl Registry {
    fn make(self: &Arc<Self>, value: u64) -> Tracked {
        let mut drops = self.drops.lock().unwrap();
        drops.push(0);
        Tracked {
            id: drops.len() - 1,
            value,
            registry: Arc::clone(self),
        }
    }

    fn is_alive(&self, id: usize) -> bool {
        self.drops.lock().unwrap()[id] == 0
    }

    fn live_count(&self) -> usize {
        self.drops
            .lock()
            .unwrap()
            .iter()
            .filter(|&&d| d == 0)
            .count()
    }

    fn clones(&self) -> usize {
        self.clones.load(Ordering::SeqCst)
    }

    fn assert_every_value_dropped_once(&self) {
        let drops = self.drops.lock().unwrap();
        for (id, &count) in drops.iter().enumerate() {
            assert_eq!(count, 1, "value {id} was dropped {count} times");
        }
    }
}

struct Tracked {
    id: usize,
    value: u64,
    registry: Arc<Registry>,
}

impl Clone for Tracked {
    fn clone(&self) -> Self {
        self.registry.clones.fetch_add(1, Ordering::SeqCst);
        let mut copy = self.registry.make(self.value);
        copy.value = self.value;
        copy
    }
}

impl Drop for Tracked {
    fn drop(&mut self) {
        // Recorded instead of asserted: panicking in drop would abort.
        self.registry.drops.lock().unwrap()[self.id] += 1;
    }
}

impl PartialEq for Tracked {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl std::fmt::Debug for Tracked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.value.fmt(f)
    }
}

fn tracked<const G: usize>(registry: &Arc<Registry>, len: usize) -> FragmentedVec<Tracked, G> {
    (0..len as u64).map(|value| registry.make(value)).collect()
}

/// Checks every read path of `v` against `model`.
fn check<const G: usize>(v: &FragmentedVec<String, G>, model: &[String]) {
    assert_eq!(v.len(), model.len());
    assert_eq!(v.is_empty(), model.is_empty());
    for (index, expected) in model.iter().enumerate() {
        assert_eq!(v.get(index), Some(expected), "get({index})");
        assert_eq!(&v[index], expected, "index {index}");
    }
    assert_eq!(v.get(model.len()), None);

    let mut iter = v.iter();
    for (position, expected) in model.iter().enumerate() {
        assert_eq!(iter.len(), model.len() - position);
        assert_eq!(iter.next(), Some(expected));
    }
    assert_eq!(iter.len(), 0);
    assert_eq!(iter.next(), None);

    let folded = v.iter().fold(Vec::new(), |mut acc, value| {
        acc.push(value);
        acc
    });
    assert!(folded.into_iter().eq(model.iter()));
    let mut visited = 0;
    v.iter().for_each(|value| {
        assert_eq!(value, &model[visited]);
        visited += 1;
    });
    assert_eq!(visited, model.len());

    let slices: Vec<&[String]> = v.slices().collect();
    assert_eq!(slices.len(), v.fragment_count());
    assert!(slices.iter().all(|slice| !slice.is_empty()));
    assert_eq!(slices.concat(), model);
    assert_eq!(v.to_vec(), model);

    let mut next = 0;
    for part in 0..v.part_count() {
        let range = v.part_range(part);
        assert_eq!(range.start, next);
        next = range.end;
    }
    assert_eq!(next, v.len());

    assert_eq!(v, &FragmentedVec::from(model.to_vec()));
}

// ---------------------------------------------------------------------------
// Construction and reads
// ---------------------------------------------------------------------------

#[test]
fn new_is_empty_with_no_parts() {
    let v: FragmentedVec<u64> = FragmentedVec::new();
    assert!(v.is_empty());
    assert_eq!(v.len(), 0);
    assert_eq!(v.part_count(), 0);
    assert_eq!(v.fragment_count(), 0);
    assert_eq!(v.get(0), None);
    assert_eq!(v.iter().next(), None);
    assert_eq!(v.slices().count(), 0);
    assert!(v.to_vec().is_empty());

    let default: FragmentedVec<u64, 4> = FragmentedVec::default();
    assert_eq!(default.part_count(), 0);
    assert!(default.is_empty());
}

#[test]
fn from_empty_vec_is_one_empty_part() {
    let v: FragmentedVec<u64> = FragmentedVec::from(Vec::new());
    assert_eq!(v.len(), 0);
    assert_eq!(v.part_count(), 1);
    assert_eq!(v.part_range(0), 0..0);
    assert_eq!(v.fragment_count(), 0);
    assert_eq!(v.iter().count(), 0);
    // Equal to `new()`: parts do not matter for equality.
    assert_eq!(v, FragmentedVec::new());
}

#[test]
fn built_vector_is_one_contiguous_fragment() {
    let v: FragmentedVec<u64> = FragmentedVec::from((0..10).collect::<Vec<_>>());
    assert_eq!(v.len(), 10);
    assert_eq!(v.fragment_count(), 1);
    assert_eq!(v.part_count(), 1);
    assert_eq!(v.part_range(0), 0..10);
    let slice = v.slices().next().unwrap();
    for i in 0..10 {
        assert!(ptr::eq(&slice[i], &v[i]));
    }
}

#[test]
fn reads_agree_for_several_groups() {
    fn run<const G: usize>() {
        for len in [0, 1, 2, 3, 5, 15, 16, 17, 33] {
            let v = numbers::<G>(len);
            assert_eq!(v.len(), len);
            for i in 0..len {
                assert_eq!(v.get(i), Some(&(i as u64)));
                assert_eq!(v[i], i as u64);
                assert_eq!(unsafe { *v.get_unchecked(i) }, i as u64);
            }
            assert_eq!(v.get(len), None);
            assert_eq!(v.get(usize::MAX), None);
            assert_eq!(v.to_vec(), (0..len as u64).collect::<Vec<_>>());
            assert_eq!(v.fragment_count(), usize::from(len > 0));
        }
    }
    run::<1>();
    run::<2>();
    run::<3>();
    run::<16>();
}

#[test]
fn from_iterator_and_into_iterator_for_reference() {
    let v: FragmentedVec<String, 3> = ["a", "b", "c", "d"].into_iter().map(String::from).collect();
    let mut seen = Vec::new();
    for value in &v {
        seen.push(value.as_str());
    }
    assert_eq!(seen, ["a", "b", "c", "d"]);
}

#[test]
fn debug_prints_like_a_list() {
    let v: FragmentedVec<u64> = numbers(4).with_replaced([(1, 9)]);
    assert_eq!(format!("{v:?}"), "[0, 9, 2, 3]");
    let empty: FragmentedVec<u64> = FragmentedVec::new();
    assert_eq!(format!("{empty:?}"), "[]");
}

#[test]
fn equality_ignores_fragmentation_and_parts() {
    let a: FragmentedVec<u64> = numbers(10);
    let b = a.with_replaced([(3, 3), (7, 7)]);
    assert_ne!(a.fragment_count(), b.fragment_count());
    assert_eq!(a, b);
    let d = a.with_replaced([(9, 100)]);
    assert_ne!(a, d);
    assert_ne!(a, numbers(9));
    let parts = numbers(4).with_appended(&(4..10).collect());
    assert_eq!(parts.part_count(), 2);
    assert_eq!(a, parts);

    let c: FragmentedVec<u64, 4> = numbers(10);
    let e = c.with_replaced([(5, 5)]);
    assert_eq!(c, e);
    assert_ne!(c, c.with_replaced([(9, 0)]));
    assert_eq!(c.to_vec(), a.to_vec());
}

#[test]
fn clone_shares_everything() {
    let a: FragmentedVec<String> = (0..8).map(|i| i.to_string()).collect();
    let b = a.clone();
    for i in 0..8 {
        assert!(ptr::eq(&a[i], &b[i]));
    }
    assert_eq!(layout(&a), layout(&b));
}

#[test]
fn zero_sized_elements() {
    fn run<const G: usize>() {
        let v: FragmentedVec<(), G> = vec![(); 7].into();
        let w = v.with_replaced([(3, ())]);
        assert_eq!(w.len(), 7);
        assert_eq!(w.iter().count(), 7);
        assert_eq!(w.get(6), Some(&()));
        assert_eq!(w.get(7), None);
    }
    run::<1>();
    run::<3>();
    run::<16>();
}

// ---------------------------------------------------------------------------
// Copies: values, sharing and fragment structure
// ---------------------------------------------------------------------------

#[test]
fn doc_diagram_fragment_counts() {
    let built: FragmentedVec<char> = "abcdefgh".chars().collect();
    assert_eq!(layout(&built), [8]);
    let d = built.with_replaced([(3, 'D')]);
    assert_eq!(layout(&d), [3, 1, 4]);
    let g = d.with_replaced([(6, 'G')]);
    assert_eq!(layout(&g), [3, 1, 2, 1, 1]);
    assert_eq!(g.iter().collect::<String>(), "abcDefGh");
    assert_eq!(d.iter().collect::<String>(), "abcDefgh");
    assert_eq!(built.iter().collect::<String>(), "abcdefgh");
}

#[test]
fn adjacent_replacements_are_separate_fragments() {
    let v = numbers::<1>(8).with_replaced([(4, 40), (3, 30)]);
    assert_eq!(layout(&v), [3, 1, 1, 3]);
    let ends = numbers::<1>(4).with_replaced([(0, 10), (3, 13)]);
    assert_eq!(layout(&ends), [1, 2, 1]);
    let all = numbers::<1>(3).with_replaced([(0, 10), (1, 11), (2, 12)]);
    assert_eq!(layout(&all), [1, 1, 1]);
    assert_eq!(all.to_vec(), [10, 11, 12]);
}

#[test]
fn replacing_a_single_element_fragment_keeps_the_count() {
    let v1 = numbers::<1>(8).with_replaced([(3, 30)]);
    let v2 = v1.with_replaced([(3, 31)]);
    assert_eq!(layout(&v2), [3, 1, 4]);
    assert_eq!(v1[3], 30);
    assert_eq!(v2[3], 31);
    assert!(!ptr::eq(&v1[3], &v2[3]));
    for i in [0, 1, 2, 4, 5, 6, 7] {
        assert!(ptr::eq(&v1[i], &v2[i]));
    }
}

#[test]
fn empty_batch_returns_an_equal_shared_vector() {
    let v = numbers::<1>(8).with_replaced([(2, 20)]);
    let same = v.with_replaced(Vec::new());
    assert_eq!(same, v);
    assert_eq!(layout(&same), layout(&v));
    for i in 0..8 {
        assert!(ptr::eq(&same[i], &v[i]));
    }
    let rejoined = v.with_replaced_and_rejoined(Vec::new(), &rejoin(1, 64, 64, 64));
    assert_eq!(layout(&rejoined), layout(&v));
}

#[test]
fn updates_may_come_in_any_order() {
    let a = numbers::<1>(10).with_replaced([(9, 90), (0, 0), (5, 50), (2, 20)]);
    assert_eq!(a.to_vec(), [0, 1, 20, 3, 4, 50, 6, 7, 8, 90]);
}

/// Checks values, address sharing and the fragment layout of one copy of a
/// freshly built vector.
fn check_single_copy<const G: usize>(len: usize, indexes: &[usize]) {
    let base = numbers::<G>(len);
    let next = base.with_replaced(indexes.iter().map(|&i| (i, 1000 + i as u64)));
    let touched: BTreeSet<usize> = indexes.iter().map(|i| i / G).collect();

    for i in 0..len {
        assert_eq!(base[i], i as u64);
        let expected = if indexes.contains(&i) {
            1000 + i as u64
        } else {
            i as u64
        };
        assert_eq!(next[i], expected, "G={G} len={len} index {i}");
        assert_eq!(
            ptr::eq(&base[i], &next[i]),
            !touched.contains(&(i / G)),
            "G={G} len={len} {indexes:?}: sharing of index {i}"
        );
    }

    // Untouched groups stay one run; each touched group is its own fragment.
    let mut expected = Vec::new();
    let mut in_run = false;
    for group in 0..len.div_ceil(G) {
        let group_len = G.min(len - group * G);
        if touched.contains(&group) {
            expected.push(group_len);
            in_run = false;
        } else if in_run {
            *expected.last_mut().unwrap() += group_len;
        } else {
            expected.push(group_len);
            in_run = true;
        }
    }
    assert_eq!(layout(&next), expected, "G={G} len={len} {indexes:?}");
    assert_eq!(next.fragment_count(), expected.len());

    // A copy of the copy keeps sharing what it does not touch.
    if len > 0 {
        let last = len - 1;
        let third = next.with_replaced([(last, 7)]);
        for i in 0..len {
            if i / G != last / G {
                assert!(ptr::eq(&next[i], &third[i]));
            }
        }
    }
}

fn check_group_shapes<const G: usize>() {
    let lengths = [1, 2, G - 1, G, G + 1, 2 * G, 3 * G + 1, 5 * G - 1, 40];
    for len in lengths {
        if len == 0 {
            continue;
        }
        let last = len - 1;
        let mid = len / 2;
        let cases: Vec<Vec<usize>> = vec![
            vec![0],
            vec![last],
            vec![mid],
            vec![0, last],
            vec![mid, (mid + 1).min(last)],
            (0..len).step_by(3).collect(),
            (0..len).collect(),
        ];
        for mut case in cases {
            case.sort_unstable();
            case.dedup();
            check_single_copy::<G>(len, &case);
        }
    }
}

#[test]
fn single_copy_shapes_group_1() {
    check_group_shapes::<1>();
}

#[test]
fn single_copy_shapes_group_2() {
    check_group_shapes::<2>();
}

#[test]
fn single_copy_shapes_group_3() {
    check_group_shapes::<3>();
}

#[test]
fn single_copy_shapes_group_16() {
    check_group_shapes::<16>();
}

#[test]
fn group_3_exact_layouts() {
    // Groups: [0..3] [3..6] [6..9] [9]
    let base = numbers::<3>(10);
    assert_eq!(layout(&base.with_replaced([(4, 0)])), [3, 3, 4]);
    // Two updates in one group make one fragment.
    let same_group = base.with_replaced([(4, 40), (5, 50), (3, 30)]);
    assert_eq!(layout(&same_group), [3, 3, 4]);
    assert_eq!(same_group.to_vec(), [0, 1, 2, 30, 40, 50, 6, 7, 8, 9]);
    // Updates in different groups of the same old fragment.
    assert_eq!(layout(&base.with_replaced([(4, 0), (7, 0)])), [3, 3, 3, 1]);
    assert_eq!(layout(&base.with_replaced([(1, 0), (7, 0)])), [3, 3, 3, 1]);
    // The short last group.
    assert_eq!(layout(&base.with_replaced([(9, 90)])), [9, 1]);
    assert_eq!(layout(&base.with_replaced([(0, 0)])), [3, 7]);
}

#[test]
fn group_larger_than_length_clones_everything_in_the_group() {
    let base = numbers::<16>(5);
    let next = base.with_replaced([(2, 20)]);
    assert_eq!(layout(&next), [5]);
    assert_eq!(next.to_vec(), [0, 1, 20, 3, 4]);
    for i in 0..5 {
        assert!(!ptr::eq(&base[i], &next[i]));
    }
    let one = numbers::<16>(1).with_replaced([(0, 9)]);
    assert_eq!(one.to_vec(), [9]);
    assert_eq!(layout(&one), [1]);
}

#[test]
fn group_cut_after_earlier_cuts() {
    // A fragment that was already cut is cut again in another group.
    let v1 = numbers::<2>(12).with_replaced([(5, 50)]);
    assert_eq!(layout(&v1), [4, 2, 6]);
    let v2 = v1.with_replaced([(9, 90), (0, 0)]);
    assert_eq!(layout(&v2), [2, 2, 2, 2, 2, 2]);
    assert_eq!(v2.to_vec(), [0, 1, 2, 3, 4, 50, 6, 7, 8, 90, 10, 11]);
    for i in [2, 3, 4, 5, 6, 7, 10, 11] {
        assert!(ptr::eq(&v1[i], &v2[i]));
    }
    for i in [0, 1, 8, 9] {
        assert!(!ptr::eq(&v1[i], &v2[i]));
    }
}

#[test]
fn every_earlier_version_keeps_its_values() {
    let mut versions: Vec<FragmentedVec<String, 3>> =
        vec![(0..20).map(|i| i.to_string()).collect()];
    let mut models: Vec<Vec<String>> = vec![(0..20).map(|i| i.to_string()).collect()];
    for step in 0..20 {
        let index = (step * 7) % 20;
        let value = format!("v{step}");
        let next = versions
            .last()
            .unwrap()
            .with_replaced([(index, value.clone())]);
        let mut model = models.last().unwrap().clone();
        model[index] = value;
        versions.push(next);
        models.push(model);
    }
    // Drop every other version; the rest must still read their own values.
    let mut index = 0;
    versions.retain(|_| {
        index += 1;
        index % 2 == 0
    });
    let mut index = 0;
    models.retain(|_| {
        index += 1;
        index % 2 == 0
    });
    for (version, model) in versions.iter().zip(&models) {
        check(version, model);
    }
}

// ---------------------------------------------------------------------------
// Panics
// ---------------------------------------------------------------------------

#[test]
#[should_panic(expected = "index out of bounds")]
fn with_replaced_out_of_bounds_panics() {
    numbers::<1>(4).with_replaced([(4, 0)]);
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn with_replaced_out_of_bounds_in_a_group_panics() {
    // Index 5 lies in the (short) last group's slot range, but past len.
    numbers::<4>(5).with_replaced([(1, 0), (5, 0)]);
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn with_replaced_on_new_panics() {
    FragmentedVec::<u64>::new().with_replaced([(0, 0)]);
}

#[test]
#[should_panic(expected = "replaced twice")]
fn duplicate_index_panics() {
    numbers::<1>(4).with_replaced([(1, 0), (2, 0), (1, 5)]);
}

#[test]
#[should_panic(expected = "replaced twice")]
fn duplicate_index_with_rejoin_panics() {
    numbers::<2>(4).with_replaced_and_rejoined([(1, 0), (1, 5)], &Rejoin::default());
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn index_out_of_bounds_panics() {
    let v = numbers::<3>(4);
    let _ = v[4];
}

#[test]
#[should_panic(expected = "multiple of GROUP")]
fn append_to_unaligned_length_panics() {
    numbers::<4>(6).with_appended(&numbers::<4>(4));
}

#[test]
fn append_unaligned_other_is_fine_for_group_1() {
    let v = numbers::<1>(3).with_appended(&numbers::<1>(5));
    assert_eq!(v.len(), 8);
}

#[test]
#[should_panic(expected = "must keep its length")]
fn replace_part_with_wrong_length_panics() {
    let v = numbers::<1>(4).with_appended(&numbers::<1>(4));
    v.with_replaced_part(1, &numbers::<1>(3));
}

#[test]
#[should_panic(expected = "must be one part")]
fn replace_part_with_several_parts_panics() {
    let v = numbers::<1>(4).with_appended(&numbers::<1>(4));
    let two = numbers::<1>(2).with_appended(&numbers::<1>(2));
    v.with_replaced_part(0, &two);
}

#[test]
#[should_panic(expected = "must be one part")]
fn replace_part_with_no_parts_panics() {
    let v: FragmentedVec<u64> = FragmentedVec::from(Vec::new());
    v.with_replaced_part(0, &FragmentedVec::new());
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn replace_part_with_bad_part_number_panics() {
    let v = numbers::<1>(4).with_appended(&numbers::<1>(4));
    v.with_replaced_part(2, &numbers::<1>(4));
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn part_range_with_bad_part_number_panics() {
    FragmentedVec::<u64>::new().part_range(0);
}

#[test]
#[should_panic(expected = "min_age must be at least 1")]
fn rejoin_with_zero_min_age_panics() {
    numbers::<1>(4).with_replaced_and_rejoined([(0, 1)], &rejoin(0, 16, 16, 4));
}

#[test]
#[should_panic(expected = "min_age must be at least 1")]
fn rejoin_settings_are_checked_even_for_an_empty_batch() {
    numbers::<1>(4).with_replaced_and_rejoined(Vec::new(), &rejoin(0, 16, 16, 4));
}

#[test]
#[should_panic(expected = "budget must not be less than Rejoin::max_window")]
fn rejoin_with_budget_below_window_panics() {
    numbers::<1>(4).with_replaced_and_rejoined([(0, 1)], &rejoin(1, 16, 15, 4));
}

#[test]
#[should_panic(expected = "max_window must be at least 1")]
fn rejoin_with_zero_max_window_panics() {
    numbers::<1>(4).with_replaced_and_rejoined([(0, 1)], &rejoin(1, 0, 16, 4));
}

#[test]
#[should_panic(expected = "sparsity must be at least 1")]
fn rejoin_with_zero_sparsity_panics() {
    numbers::<1>(4).with_replaced_and_rejoined([(0, 1)], &rejoin(1, 16, 16, 0));
}

#[test]
#[should_panic(expected = "sparsity must be at least 1")]
fn rejoin_sparsity_is_checked_even_for_an_empty_batch() {
    numbers::<3>(4).with_replaced_and_rejoined(Vec::new(), &rejoin(1, 16, 16, 0));
}

// ---------------------------------------------------------------------------
// Rejoin
// ---------------------------------------------------------------------------

/// Fragments `[0..10] [10] [11..20] [20] [21..64]`, born at part
/// generations 0, 1, 0, 2, 0.
fn two_cuts() -> (FragmentedVec<u64>, FragmentedVec<u64>) {
    let v1 = numbers::<1>(64).with_replaced([(10, 100)]);
    let v2 = v1.with_replaced([(20, 200)]);
    assert_eq!(layout(&v2), [10, 1, 9, 1, 43]);
    (v1, v2)
}

#[test]
fn rejoin_joins_settled_neighbours() {
    let (v1, v2) = two_cuts();
    let before: Vec<*const u64> = (0..64).map(|i| &v2[i] as *const u64).collect();
    // Generation 3: ages are 3, 2, 3, 1 (too young), 3, 0 (fresh), 3.
    let v3 = v2.with_replaced_and_rejoined([(60, 600)], &rejoin(2, 64, 64, 32));
    assert_eq!(layout(&v3), [20, 1, 39, 1, 3]);

    let mut model: Vec<u64> = (0..64).collect();
    model[10] = 100;
    model[20] = 200;
    assert_eq!(v2.to_vec(), model);
    model[60] = 600;
    assert_eq!(v3.to_vec(), model);

    // The joined elements moved, in the new version only.
    for i in 0..20 {
        assert!(!ptr::eq(&v3[i], &v2[i]));
        assert_eq!(&v2[i] as *const u64, before[i]);
    }
    // The joined elements are contiguous.
    for i in 1..20 {
        assert!(ptr::eq(unsafe { (&v3[0] as *const u64).add(i) }, &v3[i]));
    }
    for i in (20..60).chain(61..64) {
        assert!(ptr::eq(&v3[i], &v2[i]));
    }
    assert_eq!(v1[10], 100);
    assert_eq!(v1[20], 20);
}

#[test]
fn rejoin_skips_fragments_that_are_too_young() {
    let (_, v2) = two_cuts();
    // With min_age 3, `[10]` (age 2) is not settled, so nothing has a
    // settled neighbour.
    let v3 = v2.with_replaced_and_rejoined([(60, 600)], &rejoin(3, 64, 64, 32));
    assert_eq!(layout(&v3), [10, 1, 9, 1, 39, 1, 3]);
    // One more copy settles it.
    let v4 = v3.with_replaced_and_rejoined([(62, 620)], &rejoin(3, 64, 64, 32));
    assert_eq!(layout(&v4), [20, 1, 39, 1, 1, 1, 1]);
}

#[test]
fn rejoin_requires_enough_fragments_per_cloned_element() {
    let (_, v2) = two_cuts();
    // Joining `[0..10] [10] [11..20]` removes 2 fragments for 20 clones.
    let sparse = v2.with_replaced_and_rejoined([(60, 600)], &rejoin(2, 64, 64, 9));
    assert_eq!(layout(&sparse), [10, 1, 9, 1, 39, 1, 3]);
    let exact = v2.with_replaced_and_rejoined([(60, 600)], &rejoin(2, 64, 64, 10));
    assert_eq!(layout(&exact), [20, 1, 39, 1, 3]);
    let never = v2.with_replaced_and_rejoined([(60, 600)], &rejoin(2, 64, 64, 1));
    assert_eq!(layout(&never), [10, 1, 9, 1, 39, 1, 3]);
}

#[test]
fn rejoin_window_never_exceeds_max_window() {
    let (_, v2) = two_cuts();
    let v3 = v2.with_replaced_and_rejoined([(60, 600)], &rejoin(2, 19, 64, 32));
    // `[0..10] [10]` fit in 19, adding `[11..20]` would not.
    assert_eq!(layout(&v3), [11, 9, 1, 39, 1, 3]);
    let v3 = v2.with_replaced_and_rejoined([(60, 600)], &rejoin(2, 20, 64, 32));
    assert_eq!(layout(&v3), [20, 1, 39, 1, 3]);
    // A window smaller than every settled fragment joins nothing.
    let v3 = v2.with_replaced_and_rejoined([(60, 600)], &rejoin(2, 8, 64, 32));
    assert_eq!(layout(&v3), [10, 1, 9, 1, 39, 1, 3]);
}

#[test]
fn rejoin_never_joins_freshly_replaced_elements() {
    let v1 = numbers::<1>(32).with_replaced([(5, 50)]);
    let settings = rejoin(1, 1000, 1000, 1000);
    let v2 = v1.with_replaced_and_rejoined([(6, 60)], &settings);
    // `[6]` is fresh: it separates the settled fragments around it.
    assert_eq!(layout(&v2), [6, 1, 25]);
    let v3 = v2.with_replaced_and_rejoined([(31, 310)], &settings);
    // Everything but the new `[31]` is settled now.
    assert_eq!(layout(&v3), [31, 1]);
    assert_eq!(v3[5], 50);
    assert_eq!(v3[6], 60);
    assert_eq!(v3[31], 310);
}

#[test]
fn rejoined_fragment_joins_again_with_newer_neighbours() {
    let settings = rejoin(1, 32, 64, 32);
    let v1 = numbers::<1>(40).with_replaced([(0, 0), (2, 2), (4, 4), (6, 6)]);
    let v2 = v1.with_replaced_and_rejoined([(10, 100)], &settings);
    assert_eq!(layout(&v2), [10, 1, 29]);
    let v3 = v2.with_replaced([(12, 120), (14, 140)]);
    assert_eq!(layout(&v3), [10, 1, 1, 1, 1, 1, 25]);
    let v4 = v3.with_replaced_and_rejoined([(39, 390)], &settings);
    // `[0..10]` joins again with `[10] .. [14]`; `[15..39]` (24) would
    // overflow the window.
    assert_eq!(layout(&v4), [15, 24, 1]);
    for i in 0..15 {
        assert!(!ptr::eq(&v4[i], &v3[i]));
        assert!(!ptr::eq(&v4[i], &v2[i]));
    }
    let mut model: Vec<u64> = (0..40).collect();
    model[10] = 100;
    model[12] = 120;
    model[14] = 140;
    model[39] = 390;
    assert_eq!(v4.to_vec(), model);
    assert_eq!(layout(&v2), [10, 1, 29]);
    assert_eq!(v2[12], 12);
}

#[test]
fn rejoin_respects_budget_and_continues_where_it_stopped() {
    let settings = rejoin(1, 8, 8, 32);
    // Singles at 0..63, then `[63..199]` (too long to join) and `[199]`.
    let evens: Vec<(usize, u64)> = (0..64).step_by(2).map(|i| (i, i as u64)).collect();
    let v1 = numbers::<1>(200).with_replaced(evens);
    assert_eq!(v1.fragment_count(), 64);
    let tail = |ones: usize| {
        let mut tail = vec![1; ones];
        tail.extend([136, 1]);
        tail
    };
    let with_tail = |mut head: Vec<usize>, ones: usize| {
        head.extend(tail(ones));
        head
    };

    let mut v = v1.with_replaced_and_rejoined([(199, 0)], &settings);
    assert_eq!(layout(&v), with_tail(vec![8], 55));

    // Cut the joined block at 1 and 3. A pass that started from 0 again
    // would join `[0..8]` back first; it continues at 8 instead.
    v = v.with_replaced_and_rejoined([(1, 1), (3, 3), (199, 0)], &settings);
    assert_eq!(layout(&v), with_tail(vec![1, 1, 1, 1, 4, 8], 47));

    // `[1]` and `[3]` are settled now, but they lie behind the cursor.
    v = v.with_replaced_and_rejoined([(199, 0)], &settings);
    assert_eq!(layout(&v), with_tail(vec![1, 1, 1, 1, 4, 8, 8], 39));

    for _ in 0..4 {
        v = v.with_replaced_and_rejoined([(199, 0)], &settings);
    }
    let mut head = vec![1, 1, 1, 1, 4];
    head.extend([8; 6]);
    assert_eq!(layout(&v), with_tail(head.clone(), 7));

    // The last 7 singles reach the end of the region...
    v = v.with_replaced_and_rejoined([(199, 0)], &settings);
    head.push(7);
    assert_eq!(layout(&v), with_tail(head, 0));

    // ...and then the pass wraps around to the beginning.
    v = v.with_replaced_and_rejoined([(199, 0)], &settings);
    let mut expected = vec![8; 7];
    expected.push(7);
    expected.extend(tail(0));
    assert_eq!(layout(&v), expected);

    let stable = v.with_replaced_and_rejoined([(199, 0)], &settings);
    assert_eq!(layout(&stable), expected);
    let mut model: Vec<u64> = (0..200).collect();
    model[199] = 0;
    assert_eq!(stable.to_vec(), model);
    assert_eq!(v1[199], 199);
    assert_eq!(v1.fragment_count(), 64);
}

#[test]
fn rejoin_clones_at_most_budget_elements_per_copy() {
    let registry = Arc::new(Registry::default());
    let settings = rejoin(1, 16, 40, 32);
    let base = tracked::<1>(&registry, 300);
    let singles: Vec<(usize, Tracked)> = (0..256)
        .step_by(2)
        .map(|i| (i, registry.make(i as u64)))
        .collect();
    let mut v = base.with_replaced(singles);
    let mut fragments = v.fragment_count();
    let mut copies = 0;
    loop {
        let clones = registry.clones();
        let next = v.with_replaced_and_rejoined([(299, registry.make(0))], &settings);
        let cloned = registry.clones() - clones;
        assert!(cloned <= settings.budget, "cloned {cloned}");
        // Everything but the long tail view `[255..299]` fits in a window.
        assert!(next
            .slices()
            .all(|s| s.len() <= settings.max_window || s.len() == 44));
        copies += 1;
        let done = next.fragment_count() == fragments;
        fragments = next.fragment_count();
        v = next;
        if done {
            break;
        }
        assert!(copies < 100, "rejoining does not converge");
    }
    // 255 singles become 15 blocks of 16 and one of 15.
    let mut expected = vec![16; 15];
    expected.extend([15, 44, 1]);
    assert_eq!(layout(&v), expected);
    assert!(copies <= 256 / 32 + 2, "{copies} copies");
    drop(v);
    drop(base);
    registry.assert_every_value_dropped_once();
}

#[test]
fn rejoin_budget_covers_the_whole_copy_across_parts() {
    let registry = Arc::new(Registry::default());
    let settings = rejoin(1, 16, 16, 32);
    let mut whole = FragmentedVec::<Tracked>::new();
    for _ in 0..3 {
        whole = whole.with_appended(&tracked::<1>(&registry, 64));
    }
    // Fragment the first 32 elements of every part.
    let cuts: Vec<(usize, Tracked)> = (0..3)
        .flat_map(|part| (0..32).step_by(2).map(move |i| part * 64 + i))
        .map(|i| (i, registry.make(0)))
        .collect();
    let fragmented = whole.with_replaced(cuts);
    let clones = registry.clones();
    // One copy that touches every part.
    let _next = fragmented.with_replaced_and_rejoined(
        [
            (63, registry.make(0)),
            (127, registry.make(0)),
            (191, registry.make(0)),
        ],
        &settings,
    );
    let cloned = registry.clones() - clones;
    assert!(
        cloned <= settings.budget,
        "one copy cloned {cloned} elements, budget is {}",
        settings.budget
    );

    // Repeated copies defragment every part, within budget each time.
    let mut v = fragmented;
    let mut copies = 0;
    loop {
        let clones = registry.clones();
        let next = v.with_replaced_and_rejoined(
            [
                (63, registry.make(0)),
                (127, registry.make(0)),
                (191, registry.make(0)),
            ],
            &settings,
        );
        assert!(registry.clones() - clones <= settings.budget);
        copies += 1;
        let done = next.fragment_count() == v.fragment_count();
        v = next;
        if done {
            break;
        }
        assert!(copies < 100, "rejoining does not converge");
    }
    for part in 0..3 {
        assert_eq!(part_layout(&v, part), [16, 15, 32, 1], "part {part}");
    }
    drop(v);
    drop(whole);
    drop(_next);
    registry.assert_every_value_dropped_once();
}

#[test]
fn later_part_continues_from_its_unpaid_window() {
    let settings = rejoin(1, 8, 16, 32);
    let whole = numbers::<1>(64).with_appended(&(64..128).collect());
    let mut model: Vec<u64> = (0..128).collect();
    let mut apply = |v: &FragmentedVec<u64>, indexes: &[usize], join: bool| {
        let updates: Vec<(usize, u64)> = indexes.iter().map(|&i| (i, 1000 + i as u64)).collect();
        for &(i, value) in &updates {
            model[i] = value;
        }
        let next = if join {
            v.with_replaced_and_rejoined(updates, &settings)
        } else {
            v.with_replaced(updates)
        };
        assert_eq!(next.to_vec(), model);
        next
    };
    let ones = |n: usize| vec![1; n];
    let cat = |pieces: &[&[usize]]| pieces.concat();

    // Part 0: 7 singles. Part 1: 31 singles. Both then a long tail.
    let mut cuts: Vec<usize> = (0..8).step_by(2).collect();
    cuts.extend((64..96).step_by(2));
    let v = apply(&whole, &cuts, false);

    // Copy 1 also cuts part 0 at 20..50, work for copy 2. Part 0 joins 7,
    // part 1 joins 8 and cannot afford its next window.
    let mut cuts: Vec<usize> = (20..52).step_by(2).collect();
    cuts.extend([63, 127]);
    let v = apply(&v, &cuts, true);
    assert_eq!(part_layout(&v, 1), cat(&[&[8], &ones(23), &[32, 1]]));

    // Copy 2: part 0 spends the whole budget, part 1 gets nothing and keeps
    // its place. The cuts at 65 and 67 lie behind that place.
    let v = apply(&v, &[63, 65, 67, 127], true);
    assert_eq!(
        part_layout(&v, 0),
        cat(&[&[7, 13, 8, 8], &ones(15), &[12, 1]])
    );
    assert_eq!(
        part_layout(&v, 1),
        cat(&[&[1, 1, 1, 1, 4], &ones(23), &[32, 1]])
    );

    // Copy 3: part 0 finishes and leaves 1 element of budget: not enough.
    let v = apply(&v, &[63, 127], true);
    assert_eq!(part_layout(&v, 0), [7, 13, 8, 8, 8, 7, 12, 1]);
    assert_eq!(
        part_layout(&v, 1),
        cat(&[&[1, 1, 1, 1, 4], &ones(23), &[32, 1]])
    );

    // Copy 4: part 1 continues at 8, not at the settled cuts behind it.
    let v = apply(&v, &[63, 127], true);
    assert_eq!(
        part_layout(&v, 1),
        cat(&[&[1, 1, 1, 1, 4, 8, 8], &ones(7), &[32, 1]])
    );

    // Copy 5 reaches the end of part 1, copy 6 wraps around.
    let v = apply(&v, &[63, 127], true);
    assert_eq!(part_layout(&v, 1), [1, 1, 1, 1, 4, 8, 8, 7, 32, 1]);
    let v = apply(&v, &[63, 127], true);
    assert_eq!(part_layout(&v, 1), [8, 8, 8, 7, 32, 1]);
    let stable = apply(&v, &[63, 127], true);
    assert_eq!(layout(&stable), layout(&v));
    assert_eq!(part_layout(&stable, 0), [7, 13, 8, 8, 8, 7, 12, 1]);
}

/// A freshly built `0..len` with each index of `singles` replaced, so that
/// every single is a fragment of its own, born one copy ago.
fn with_singles(len: usize, singles: &[usize]) -> FragmentedVec<u64> {
    numbers(len).with_replaced(singles.iter().map(|&i| (i, 1000 + i as u64)))
}

#[test]
fn large_fragments_do_not_open_or_close_a_join() {
    let v1 = with_singles(63, &[30, 31, 62]);
    assert_eq!(layout(&v1), [30, 1, 1, 30, 1]);
    let v2 = v1.with_replaced_and_rejoined([(62, 0)], &rejoin(1, 32, 32, 4));
    assert_eq!(layout(&v2), [30, 2, 30, 1]);
    for i in (0..30).chain(32..62) {
        assert!(ptr::eq(&v1[i], &v2[i]));
    }
    assert!(!ptr::eq(&v1[30], &v2[30]));
    assert!(ptr::eq(unsafe { (&v2[30] as *const u64).add(1) }, &v2[31]));
    assert_eq!(v2[30], 1030);
    assert_eq!(v2[31], 1031);
}

#[test]
fn large_fragment_in_the_middle_is_swallowed() {
    let v1 = with_singles(13, &[0, 1, 2, 9, 10, 11, 12]);
    assert_eq!(layout(&v1), [1, 1, 1, 6, 1, 1, 1, 1]);
    // 6 fragments removed for 12 clones passes `sparsity` 4.
    let v2 = v1.with_replaced_and_rejoined([(12, 0)], &rejoin(1, 32, 32, 4));
    assert_eq!(layout(&v2), [12, 1]);
    for i in 0..12 {
        assert!(!ptr::eq(&v1[i], &v2[i]));
        assert_eq!(v2[i], v1[i]);
    }
}

/// Like `with_singles`, with drop- and clone-counted values.
fn tracked_with_singles(
    registry: &Arc<Registry>,
    len: usize,
    singles: &[usize],
) -> FragmentedVec<Tracked> {
    tracked::<1>(registry, len)
        .with_replaced(singles.iter().map(|&i| (i, registry.make(1000 + i as u64))))
}

#[test]
fn too_sparse_window_joins_each_side_of_a_large_fragment_alone() {
    let registry = Arc::new(Registry::default());
    let v1 = tracked_with_singles(&registry, 25, &[0, 1, 22, 23, 24]);
    assert_eq!(layout(&v1), [1, 1, 20, 1, 1, 1]);
    // As a whole, 4 fragments removed for 24 clones fails `sparsity` 4;
    // each side, 1 removed for 2 clones, passes.
    let clones = registry.clones();
    let v2 = v1.with_replaced_and_rejoined([(24, registry.make(0))], &rejoin(1, 32, 32, 4));
    assert_eq!(layout(&v2), [2, 20, 2, 1]);
    assert_eq!(registry.clones() - clones, 4);
    for i in 2..22 {
        assert!(ptr::eq(&v1[i], &v2[i]));
    }
    for i in [0, 1, 22, 23] {
        assert!(!ptr::eq(&v1[i], &v2[i]));
        assert_eq!(v1[i], v2[i]);
    }
    assert!(ptr::eq(
        unsafe { (&v2[0] as *const Tracked).add(1) },
        &v2[1]
    ));
    assert!(ptr::eq(
        unsafe { (&v2[22] as *const Tracked).add(1) },
        &v2[23]
    ));
    drop((v1, v2));
    registry.assert_every_value_dropped_once();
}

#[test]
fn whole_window_join_is_preferred_when_it_passes() {
    let v1 = with_singles(25, &[0, 1, 22, 23, 24]);
    // With `sparsity` 6 the whole window passes: 4 * 6 >= 24.
    let v2 = v1.with_replaced_and_rejoined([(24, 0)], &rejoin(1, 32, 32, 6));
    assert_eq!(layout(&v2), [24, 1]);

    // Two large fragments in the middle, swallowed: 7 * 4 >= 26.
    let v1 = with_singles(27, &[0, 1, 12, 13, 24, 25, 26]);
    assert_eq!(layout(&v1), [1, 1, 10, 1, 1, 10, 1, 1, 1]);
    let v2 = v1.with_replaced_and_rejoined([(26, 0)], &rejoin(1, 32, 32, 4));
    assert_eq!(layout(&v2), [26, 1]);
    for i in 0..26 {
        assert!(!ptr::eq(&v1[i], &v2[i]));
        assert_eq!(v1[i], v2[i]);
    }
}

#[test]
fn too_sparse_window_with_several_large_fragments() {
    // 7 * 4 < 30: the whole fails, each pair passes.
    let v1 = with_singles(31, &[0, 1, 14, 15, 28, 29, 30]);
    assert_eq!(layout(&v1), [1, 1, 12, 1, 1, 12, 1, 1, 1]);
    let v2 = v1.with_replaced_and_rejoined([(30, 0)], &rejoin(1, 32, 32, 4));
    assert_eq!(layout(&v2), [2, 12, 2, 12, 2, 1]);
    for i in (2..14).chain(16..28) {
        assert!(ptr::eq(&v1[i], &v2[i]));
    }
    assert_eq!(v2.to_vec()[..30], v1.to_vec()[..30]);
}

#[test]
fn only_the_sides_that_pass_are_joined() {
    // A lone single on the left cannot be joined; the pair on the right can.
    let v1 = with_singles(24, &[0, 21, 22, 23]);
    assert_eq!(layout(&v1), [1, 20, 1, 1, 1]);
    let v2 = v1.with_replaced_and_rejoined([(23, 0)], &rejoin(1, 32, 32, 4));
    assert_eq!(layout(&v2), [1, 20, 2, 1]);
    for i in 0..21 {
        assert!(ptr::eq(&v1[i], &v2[i]));
    }

    // `[4] [1]` fails the rule on its own (1 * 4 < 5), so nothing joins
    // there; `[1] [1]` on the other side still does.
    let v1 = with_singles(28, &[4, 25, 26, 27]);
    assert_eq!(layout(&v1), [4, 1, 20, 1, 1, 1]);
    let v2 = v1.with_replaced_and_rejoined([(27, 0)], &rejoin(1, 32, 32, 4));
    assert_eq!(layout(&v2), [4, 1, 20, 2, 1]);
    for i in 0..25 {
        assert!(ptr::eq(&v1[i], &v2[i]));
    }

    // Both sides fail alone (`[1] [4]`: 1 * 4 < 5): nothing joins at all.
    let v1 = with_singles(31, &[4, 25, 30]);
    assert_eq!(layout(&v1), [4, 1, 20, 1, 4, 1]);
    let v2 = v1.with_replaced_and_rejoined([(30, 0)], &rejoin(1, 32, 32, 4));
    assert_eq!(layout(&v2), [4, 1, 20, 1, 4, 1]);
    for i in 0..30 {
        assert!(ptr::eq(&v1[i], &v2[i]));
    }
}

#[test]
fn budget_can_run_out_between_the_sides_of_a_window() {
    let registry = Arc::new(Registry::default());
    let settings = rejoin(1, 32, 32, 4);
    // `[1] x 29`, `[40]`, then the window `[1] [1] [20] [1] [1]`.
    let mut singles: Vec<usize> = (0..29).collect();
    singles.extend([69, 70, 91, 92, 93]);
    let v1 = tracked_with_singles(&registry, 94, &singles);
    let mut expected = vec![1; 29];
    expected.extend([40, 1, 1, 20, 1, 1, 1]);
    assert_eq!(layout(&v1), expected);

    // The 29 singles take 29 of 32; the left pair takes 2 more and the
    // right pair cannot be paid for.
    let clones = registry.clones();
    let v2 = v1.with_replaced_and_rejoined([(93, registry.make(0))], &settings);
    assert_eq!(layout(&v2), [29, 40, 2, 20, 1, 1, 1]);
    assert_eq!(registry.clones() - clones, 31);

    // Cut the first block without joining: the cursor stays where it is.
    let v3 = v2.with_replaced([(5, registry.make(5)), (7, registry.make(7))]);
    assert_eq!(layout(&v3), [5, 1, 1, 1, 21, 40, 2, 20, 1, 1, 1]);

    // The next copy continues exactly at the right pair, although the cuts
    // behind it are settled now.
    let clones = registry.clones();
    let v4 = v3.with_replaced_and_rejoined([(93, registry.make(0))], &settings);
    assert_eq!(layout(&v4), [5, 1, 1, 1, 21, 40, 2, 20, 2, 1]);
    assert_eq!(registry.clones() - clones, 2);
    for i in 0..91 {
        assert!(ptr::eq(&v3[i], &v4[i]));
    }

    // Then it starts over and joins the cuts. `[5]` and `[21]` are larger
    // than `sparsity`, so only the three singles between them join.
    let clones = registry.clones();
    let v5 = v4.with_replaced_and_rejoined([(93, registry.make(0))], &settings);
    assert_eq!(layout(&v5), [5, 3, 21, 40, 2, 20, 2, 1]);
    assert_eq!(registry.clones() - clones, 3);
    let values: Vec<u64> = v5.iter().map(|t| t.value).collect();
    let mut model: Vec<u64> = (0..94).collect();
    for &i in &singles {
        model[i] = 1000 + i as u64;
    }
    model[5] = 5;
    model[7] = 7;
    model[93] = 0;
    assert_eq!(values, model);
    drop((v1, v2, v3, v4, v5));
    registry.assert_every_value_dropped_once();
}

#[test]
fn trailing_large_fragments_stay_untouched_and_in_order() {
    // Build `[1] [1] [1] [5] [6] [1]`; the `[6]` is a joined fragment so
    // that it does not merge with the `[5]` view.
    let v1 = with_singles(15, &[8, 10, 12, 14]);
    let v2 = v1.with_replaced_and_rejoined([(0, 100)], &rejoin(1, 6, 6, 4));
    assert_eq!(layout(&v2), [1, 7, 6, 1]);
    let v3 = v2.with_replaced([(1, 101), (2, 102)]);
    assert_eq!(layout(&v3), [1, 1, 1, 5, 6, 1]);

    let v4 = v3.with_replaced_and_rejoined([(14, 114)], &rejoin(1, 32, 32, 4));
    assert_eq!(layout(&v4), [3, 5, 6, 1]);
    for i in 3..14 {
        assert!(ptr::eq(&v3[i], &v4[i]));
    }
    let slices: Vec<&[u64]> = v4.slices().collect();
    assert_eq!(slices[0], [100, 101, 102]);
    assert_eq!(slices[1], [3, 4, 5, 6, 7]);
    assert_eq!(slices[2], [1008, 9, 1010, 11, 1012, 13]);
    assert_eq!(slices[3], [114]);
}

#[test]
fn budget_is_charged_only_for_joined_elements() {
    let registry = Arc::new(Registry::default());
    let base = tracked::<1>(&registry, 13);
    let v1 = base.with_replaced([0, 1, 2, 9, 10, 11, 12].map(|i| (i, registry.make(i as u64))));
    assert_eq!(layout(&v1), [1, 1, 1, 6, 1, 1, 1, 1]);
    let clones = registry.clones();
    // The first window is `[1] [1] [1] [5]` (8 elements) but joins only 3;
    // the 5 left in the budget pay for the second window of 4.
    let v2 = v1.with_replaced_and_rejoined([(8, registry.make(8))], &rejoin(1, 8, 8, 4));
    assert_eq!(layout(&v2), [3, 5, 1, 4]);
    assert_eq!(registry.clones() - clones, 7);
    for i in 3..8 {
        assert!(ptr::eq(&v1[i], &v2[i]));
    }
    drop((base, v1, v2));
    registry.assert_every_value_dropped_once();
}

#[test]
fn empty_batch_does_not_age_the_vector() {
    let settings = rejoin(3, 64, 64, 32);
    let v1 = numbers::<1>(32).with_replaced([(10, 100)]);
    let v2 = v1.with_replaced([(11, 110)]);
    let mut v = v2.clone();
    for _ in 0..10 {
        v = v.with_replaced_and_rejoined(Vec::new(), &settings);
        v = v.with_replaced(Vec::new());
    }
    // Generation 3: `[10]` is only 2 copies old.
    let v3 = v.with_replaced_and_rejoined([(31, 310)], &settings);
    assert_eq!(layout(&v3), [10, 1, 1, 19, 1]);
    // Generation 4: `[10]` is settled, `[11]` (age 2) is not.
    let v4 = v3.with_replaced_and_rejoined([(30, 300)], &settings);
    assert_eq!(layout(&v4), [11, 1, 18, 1, 1]);
}

#[test]
fn parts_age_only_when_a_copy_touches_them() {
    let settings = rejoin(2, 64, 64, 32);
    let whole = numbers::<1>(16).with_appended(&numbers::<1>(16));
    let mut v = whole.with_replaced([(3, 30)]);
    // Many copies of the second part only.
    for i in 0..10 {
        v = v.with_replaced_and_rejoined([(16 + i, 0)], &settings);
    }
    // First part, generation 2: `[3]` is 1 copy old.
    v = v.with_replaced_and_rejoined([(10, 100)], &settings);
    assert_eq!(part_layout(&v, 0), [3, 1, 6, 1, 5]);
    // Generation 3: `[0..3] [3] [4..10]` join; `[10]` is too young.
    v = v.with_replaced_and_rejoined([(14, 140)], &settings);
    assert_eq!(part_layout(&v, 0), [10, 1, 3, 1, 1]);
    assert_eq!(v[3], 30);
    assert_eq!(v[10], 100);
    assert_eq!(v[14], 140);
}

#[test]
fn rejoin_with_groups() {
    let settings = rejoin(1, 16, 64, 32);
    let v1 = numbers::<2>(32).with_replaced([(0, 0), (2, 2), (4, 4), (6, 6)]);
    assert_eq!(layout(&v1), [2, 2, 2, 2, 24]);
    let v2 = v1.with_replaced_and_rejoined([(31, 310)], &settings);
    assert_eq!(layout(&v2), [8, 22, 2]);
    let mut model: Vec<u64> = (0..32).collect();
    model[31] = 310;
    assert_eq!(v2.to_vec(), model);
    for i in 0..32 {
        assert_eq!(v2[i], model[i]);
        assert_eq!(unsafe { *v2.get_unchecked(i) }, model[i]);
    }
    for i in 0..8 {
        assert!(!ptr::eq(&v1[i], &v2[i]));
    }
    for i in 8..30 {
        assert!(ptr::eq(&v1[i], &v2[i]));
    }

    // A short last group joins as well.
    let v1 = numbers::<3>(10).with_replaced([(3, 3), (9, 9)]);
    assert_eq!(layout(&v1), [3, 3, 3, 1]);
    let v2 = v1.with_replaced_and_rejoined([(0, 100)], &settings);
    assert_eq!(layout(&v2), [3, 7]);
    assert_eq!(v2.to_vec(), [100, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    for i in 0..10 {
        assert_eq!(v2[i], v2.to_vec()[i]);
    }
}

// ---------------------------------------------------------------------------
// Parts
// ---------------------------------------------------------------------------

#[test]
fn append_shares_values_and_keeps_dense_indexes() {
    let a = numbers::<1>(5);
    let b: FragmentedVec<u64> = (10..13).collect();
    let c = a.with_appended(&b);
    assert_eq!(c.len(), 8);
    assert_eq!(c.part_count(), 2);
    assert_eq!(c.part_range(0), 0..5);
    assert_eq!(c.part_range(1), 5..8);
    assert_eq!(c.to_vec(), [0, 1, 2, 3, 4, 10, 11, 12]);
    for i in 0..5 {
        assert!(ptr::eq(&c[i], &a[i]));
    }
    for i in 0..3 {
        assert!(ptr::eq(&c[5 + i], &b[i]));
    }
    assert_eq!(c.fragment_count(), 2);

    let from_new = FragmentedVec::new().with_appended(&a);
    assert_eq!(from_new.part_count(), 1);
    assert_eq!(from_new, a);
    let nothing = a.with_appended(&FragmentedVec::new());
    assert_eq!(nothing.part_count(), 1);
    assert_eq!(nothing, a);
}

#[test]
fn append_multi_part_vectors() {
    let ab = numbers::<1>(2).with_appended(&numbers::<1>(3));
    let cd = numbers::<1>(4).with_appended(&numbers::<1>(1));
    let all = ab.with_appended(&cd);
    assert_eq!(all.part_count(), 4);
    let ranges: Vec<_> = (0..4).map(|p| all.part_range(p)).collect();
    assert_eq!(ranges, [0..2, 2..5, 5..9, 9..10]);
    assert_eq!(all.to_vec(), [0, 1, 0, 1, 2, 0, 1, 2, 3, 0]);
}

#[test]
fn empty_parts_stay_parts() {
    let a = numbers::<1>(3);
    let empty: FragmentedVec<u64> = Vec::new().into();
    let v = a
        .with_appended(&empty)
        .with_appended(&a)
        .with_appended(&empty);
    assert_eq!(v.part_count(), 4);
    assert_eq!(v.part_range(1), 3..3);
    assert_eq!(v.part_range(3), 6..6);
    assert_eq!(v.fragment_count(), 2);
    assert_eq!(v.to_vec(), [0, 1, 2, 0, 1, 2]);
    assert_eq!(v.iter().len(), 6);
    assert_eq!(v.iter().count(), 6);
    assert_eq!(v.iter().fold(0, |acc, x| acc * 2 + x), 36);

    let w = v.with_replaced([(2, 20), (3, 30)]);
    assert_eq!(w.to_vec(), [0, 1, 20, 30, 1, 2]);
    assert_eq!(w.part_count(), 4);
    // An empty part can be replaced by another empty vector.
    let x = w.with_replaced_part(1, &FragmentedVec::from(Vec::new()));
    assert_eq!(x, w);
    assert_eq!(x.part_count(), 4);

    let only_empty = FragmentedVec::<u64>::new()
        .with_appended(&empty)
        .with_appended(&empty);
    assert_eq!(only_empty.part_count(), 2);
    assert_eq!(only_empty.iter().next(), None);
    assert_eq!(only_empty.iter().fold(0, |acc, _| acc + 1), 0);
}

#[test]
fn with_replaced_uses_global_indexes_across_parts() {
    let a = numbers::<1>(4);
    let b: FragmentedVec<u64> = (10..15).collect();
    let c: FragmentedVec<u64> = (20..23).collect();
    let v = a.with_appended(&b).with_appended(&c);
    // First and last index of every part, in one batch.
    let w = v.with_replaced([(11, 222), (0, 0), (3, 33), (4, 110), (8, 114), (9, 220)]);
    assert_eq!(
        w.to_vec(),
        [0, 1, 2, 33, 110, 11, 12, 13, 114, 220, 21, 222]
    );
    assert_eq!(w.part_count(), 3);
    assert_eq!(w.part_range(1), 4..9);
    for i in [1, 2, 5, 6, 7, 10] {
        assert!(ptr::eq(&v[i], &w[i]));
    }
    // Untouched parts keep their fragments.
    let only_middle = v.with_replaced([(6, 0)]);
    assert_eq!(layout(&only_middle), [4, 2, 1, 2, 3]);
    for i in (0..4).chain(9..12) {
        assert!(ptr::eq(&v[i], &only_middle[i]));
    }
    assert_eq!(v.to_vec(), [0, 1, 2, 3, 10, 11, 12, 13, 14, 20, 21, 22]);
}

#[test]
fn replace_part_with_the_same_vector_is_a_no_op() {
    let a = numbers::<1>(4);
    let b: FragmentedVec<u64> = (10..15).collect();
    let v = a.with_appended(&b);
    let w = v.with_replaced_part(1, &b);
    assert_eq!(w, v);
    assert_eq!(layout(&w), layout(&v));
    for i in 0..9 {
        assert!(ptr::eq(&v[i], &w[i]));
    }
}

#[test]
fn replace_part_with_a_newer_copy() {
    let a = numbers::<1>(4);
    let b: FragmentedVec<u64> = (10..15).collect();
    let c: FragmentedVec<u64> = (20..23).collect();
    let v = a.with_appended(&b).with_appended(&c);
    let b2 = b.with_replaced([(1, 111), (4, 114)]);
    let w = v.with_replaced_part(1, &b2);
    assert_eq!(w.to_vec(), [0, 1, 2, 3, 10, 111, 12, 13, 114, 20, 21, 22]);
    assert_eq!(w.part_range(1), 4..9);
    assert_eq!(part_layout(&w, 1), layout(&b2));
    for i in (0..4).chain(9..12) {
        assert!(ptr::eq(&v[i], &w[i]));
    }
    for i in 0..5 {
        assert!(ptr::eq(&w[4 + i], &b2[i]));
    }
    // `v` and `b` are untouched.
    assert_eq!(v.to_vec(), [0, 1, 2, 3, 10, 11, 12, 13, 14, 20, 21, 22]);
    assert_eq!(b.to_vec(), [10, 11, 12, 13, 14]);

    // The first and last parts as well.
    let a2 = a.with_replaced([(0, 100)]);
    let c2 = c.with_replaced([(2, 222)]);
    let x = w.with_replaced_part(0, &a2).with_replaced_part(2, &c2);
    assert_eq!(
        x.to_vec(),
        [100, 1, 2, 3, 10, 111, 12, 13, 114, 20, 21, 222]
    );
    // Replacing a part discards updates made to it through the whole.
    let y = v.with_replaced([(5, 0)]).with_replaced_part(1, &b);
    assert_eq!(y, v);
}

#[test]
fn replaced_part_keeps_its_own_clock() {
    // The part brought in by `with_replaced_part` carries its age along: a
    // copy of the whole joins it as if it had been copied in place.
    let settings = rejoin(2, 64, 64, 32);
    let b = numbers::<1>(16);
    let b1 = b.with_replaced([(3, 30)]);
    let b2 = b1.with_replaced([(12, 120)]);
    let whole = numbers::<1>(8).with_appended(&b);
    let swapped = whole.with_replaced_part(1, &b2);
    // Generation 3 of the second part: `[3]` is settled, `[12]` is not.
    let next = swapped.with_replaced_and_rejoined([(8 + 15, 150)], &settings);
    assert_eq!(part_layout(&next, 1), [12, 1, 2, 1]);
    assert_eq!(part_layout(&next, 0), [8]);
}

#[test]
fn parts_with_groups() {
    let a = numbers::<4>(8);
    let b: FragmentedVec<u64, 4> = (100..104).collect();
    let short: FragmentedVec<u64, 4> = (200..206).collect();
    let v = a.with_appended(&b).with_appended(&short);
    assert_eq!(v.len(), 18);
    assert_eq!(v.part_range(2), 12..18);
    for i in 0..18 {
        let expected = match i {
            0..=7 => i as u64,
            8..=11 => 100 + (i - 8) as u64,
            _ => 200 + (i - 12) as u64,
        };
        assert_eq!(v[i], expected);
        assert_eq!(unsafe { *v.get_unchecked(i) }, expected);
    }
    for i in 0..8 {
        assert!(ptr::eq(&v[i], &a[i]));
    }

    // The short group of the last part, and the first element of a part.
    let w = v.with_replaced([(17, 0), (8, 0)]);
    assert_eq!(layout(&w), [8, 4, 4, 2]);
    for i in (0..8).chain(12..16) {
        assert!(ptr::eq(&v[i], &w[i]));
    }
    for i in (8..12).chain(16..18) {
        assert!(!ptr::eq(&v[i], &w[i]));
    }

    // Replace the middle part with a newer copy.
    let b2 = b.with_replaced([(3, 333)]);
    let x = w.with_replaced_part(1, &b2);
    assert_eq!(x[11], 333);
    assert_eq!(x[8], 100);
    for i in (0..8).chain(12..18) {
        assert!(ptr::eq(&w[i], &x[i]));
    }
    // Replace the short last part.
    let short2 = short.with_replaced([(5, 555)]);
    let y = x.with_replaced_part(2, &short2);
    assert_eq!(y[17], 555);
    assert_eq!(y[16], 204);
    for i in 0..12 {
        assert!(ptr::eq(&x[i], &y[i]));
    }
}

#[test]
#[should_panic(expected = "multiple of GROUP")]
fn append_after_a_short_last_part_panics() {
    let v = numbers::<4>(8).with_appended(&numbers::<4>(6));
    v.with_appended(&numbers::<4>(4));
}

#[test]
fn append_to_empty_vectors_with_groups() {
    let empty: FragmentedVec<u64, 3> = Vec::new().into();
    let v = empty.with_appended(&numbers::<3>(5));
    assert_eq!(v.part_count(), 2);
    assert_eq!(v.part_range(1), 0..5);
    assert_eq!(v.to_vec(), [0, 1, 2, 3, 4]);
    let w = v.with_replaced([(4, 40)]);
    assert_eq!(w.to_vec(), [0, 1, 2, 3, 40]);
}

// ---------------------------------------------------------------------------
// Iterator
// ---------------------------------------------------------------------------

#[test]
fn iterator_size_is_exact_while_iterating() {
    let v = numbers::<1>(10)
        .with_replaced([(3, 3), (4, 4), (9, 9)])
        .with_appended(&numbers::<1>(4));
    let mut iter = v.iter();
    for remaining in (0..14).rev() {
        assert!(iter.next().is_some());
        assert_eq!(iter.size_hint(), (remaining, Some(remaining)));
        assert_eq!(iter.len(), remaining);
    }
    assert_eq!(iter.next(), None);
    // Fused.
    assert_eq!(iter.next(), None);
    assert_eq!(iter.len(), 0);
}

#[test]
fn iterator_count_clone_and_fold_mid_way() {
    let v = numbers::<3>(21)
        .with_replaced([(0, 100), (7, 107), (20, 120)])
        .with_appended(&FragmentedVec::from(Vec::new()));
    let v = FragmentedVec::<u64, 3>::from(vec![50, 51, 52])
        .with_appended(&v)
        .with_appended(&numbers::<3>(2));
    let model = v.to_vec();
    assert_eq!(v.iter().count(), model.len());

    for skip in 0..=model.len() {
        let mut iter = v.iter();
        for _ in 0..skip {
            iter.next();
        }
        assert_eq!(iter.clone().count(), model.len() - skip);
        let copy = iter.clone();
        let folded = iter.fold(Vec::new(), |mut acc, &x| {
            acc.push(x);
            acc
        });
        assert_eq!(folded, model[skip..]);
        assert!(copy.copied().eq(model[skip..].iter().copied()));
    }
}

#[test]
fn iterator_of_empty_vectors() {
    let new: FragmentedVec<u64> = FragmentedVec::new();
    assert_eq!(new.iter().len(), 0);
    assert_eq!(new.iter().next(), None);
    assert_eq!(new.iter().fold(7, |acc, _| acc + 1), 7);
    let empty: FragmentedVec<u64, 16> = FragmentedVec::from(Vec::new());
    assert_eq!(empty.iter().size_hint(), (0, Some(0)));
    assert_eq!(empty.iter().clone().next(), None);
}

// ---------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------

#[test]
fn every_value_is_dropped_exactly_once() {
    fn run<const G: usize>() {
        let registry = Arc::new(Registry::default());
        {
            let settings = rejoin(1, 16, 32, 8);
            let base = tracked::<G>(&registry, 48);
            let mut versions = vec![base.clone()];
            for step in 0..30 {
                let index = (step * 13) % 48;
                let last = versions.last().unwrap();
                let next = if step % 3 == 0 {
                    last.with_replaced_and_rejoined([(index, registry.make(0))], &settings)
                } else {
                    last.with_replaced([
                        (index, registry.make(0)),
                        ((index + 1) % 48, registry.make(1)),
                    ])
                };
                versions.push(next);
                if step % 4 == 0 {
                    versions.remove(0);
                }
            }
            let combined = versions[0].with_appended(&base);
            let swapped = combined.with_replaced_part(1, versions.last().unwrap());
            drop(combined);
            versions.push(swapped);
        }
        assert_eq!(registry.live_count(), 0);
        registry.assert_every_value_dropped_once();
    }
    run::<1>();
    run::<3>();
    run::<16>();
}

#[test]
fn replaced_value_dies_with_the_last_version_that_sees_it() {
    let registry = Arc::new(Registry::default());
    let v0 = tracked::<1>(&registry, 8);
    let first = registry.make(100);
    let first_id = first.id;
    let v1 = v0.with_replaced([(3, first)]);
    let v2 = v1.with_replaced([(3, registry.make(200))]);
    let v3 = v2.clone();
    assert!(registry.is_alive(first_id));
    drop(v1);
    // `v2` and `v3` no longer see it.
    assert!(!registry.is_alive(first_id));
    assert_eq!(v3[3].value, 200);
    assert_eq!(v0[3].value, 3);
    drop((v0, v2, v3));
    registry.assert_every_value_dropped_once();
}

#[test]
fn replaced_group_dies_with_the_last_version_that_sees_it() {
    let registry = Arc::new(Registry::default());
    let v0 = tracked::<4>(&registry, 10);
    let v1 = v0.with_replaced([(5, registry.make(100))]);
    // Group 1 of `v1` holds the new value and clones of 4, 6, 7.
    let group_ids: Vec<usize> = (4..8).map(|i| v1[i].id).collect();
    let v2 = v1.with_replaced([(6, registry.make(200))]);
    let fork = v1.clone();
    drop(v1);
    assert!(group_ids.iter().all(|&id| registry.is_alive(id)));
    drop(fork);
    assert!(group_ids.iter().all(|&id| !registry.is_alive(id)));
    // `v2` cloned the group of `v1`, new value included.
    assert_eq!(v2[5].value, 100);
    assert_eq!(v2[6].value, 200);
    drop((v0, v2));
    registry.assert_every_value_dropped_once();
}

#[test]
fn replaced_original_value_is_kept_alive_by_views_of_its_allocation() {
    // An allocation is freed only once no fragment points into it: the
    // views `[0..3]` and `[4..8]` of `v1` keep the original value 3 alive.
    let registry = Arc::new(Registry::default());
    let v0 = tracked::<1>(&registry, 8);
    let original_id = v0[3].id;
    let v1 = v0.with_replaced([(3, registry.make(100))]);
    drop(v0);
    assert!(registry.is_alive(original_id));
    drop(v1);
    assert!(!registry.is_alive(original_id));
    registry.assert_every_value_dropped_once();
}

#[test]
fn joining_releases_old_allocations_with_the_old_versions() {
    let registry = Arc::new(Registry::default());
    let v0 = tracked::<1>(&registry, 16);
    let v1 = v0.with_replaced([(3, registry.make(30)), (9, registry.make(90))]);
    let clones = registry.clones();
    let v2 = v1.with_replaced_and_rejoined([(15, registry.make(150))], &rejoin(1, 64, 64, 32));
    assert_eq!(layout(&v2), [15, 1]);
    assert_eq!(registry.clones() - clones, 15);
    let ids: Vec<usize> = v2.iter().map(|t| t.id).collect();
    drop(v0);
    drop(v1);
    // Only the values of `v2` are left: its 15 clones and its new value.
    assert_eq!(registry.live_count(), 16);
    assert!(ids.iter().all(|&id| registry.is_alive(id)));
    let values: Vec<u64> = v2.iter().map(|t| t.value).collect();
    assert_eq!(
        values,
        [0, 1, 2, 30, 4, 5, 6, 7, 8, 90, 10, 11, 12, 13, 14, 150]
    );
    drop(v2);
    assert_eq!(registry.live_count(), 0);
    registry.assert_every_value_dropped_once();
}

#[test]
fn panicking_copy_does_not_leak() {
    let registry = Arc::new(Registry::default());
    let v = tracked::<1>(&registry, 4);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        v.with_replaced([(1, registry.make(0)), (9, registry.make(0))])
    }));
    assert!(result.is_err());
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        v.with_replaced([(1, registry.make(0)), (1, registry.make(0))])
    }));
    assert!(result.is_err());
    drop(v);
    assert_eq!(registry.live_count(), 0);
    registry.assert_every_value_dropped_once();
}

// ---------------------------------------------------------------------------
// Threads
// ---------------------------------------------------------------------------

#[test]
fn send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<FragmentedVec<String>>();
    assert_send_sync::<FragmentedVec<String, 16>>();
    assert_send_sync::<FragmentedVecIter<'static, String>>();
    assert_send_sync::<Rejoin>();

    // Fails to compile (ambiguous impl) if the type is Send / Sync.
    trait AmbiguousIfSend<A> {
        fn some_item() {}
    }
    impl<T: ?Sized> AmbiguousIfSend<()> for T {}
    impl<T: ?Sized + Send> AmbiguousIfSend<u8> for T {}
    trait AmbiguousIfSync<A> {
        fn some_item() {}
    }
    impl<T: ?Sized> AmbiguousIfSync<()> for T {}
    impl<T: ?Sized + Sync> AmbiguousIfSync<u8> for T {}

    <FragmentedVec<std::rc::Rc<u8>> as AmbiguousIfSend<_>>::some_item();
    <FragmentedVec<std::rc::Rc<u8>> as AmbiguousIfSync<_>>::some_item();
    // `Cell` is Send but not Sync, so the vector is neither.
    <FragmentedVec<std::cell::Cell<u8>> as AmbiguousIfSend<_>>::some_item();
    <FragmentedVec<std::cell::Cell<u8>> as AmbiguousIfSync<_>>::some_item();
}

#[test]
fn copies_derived_on_several_threads() {
    let base: FragmentedVec<String, 2> = (0..64).map(|i| i.to_string()).collect();
    let results: Vec<(usize, FragmentedVec<String, 2>)> = thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|t| {
                let base = &base;
                scope.spawn(move || {
                    let mut v = base.clone();
                    for step in 0..10 {
                        let index = (t * 16 + step * 5) % 64;
                        v = v.with_replaced_and_rejoined(
                            [(index, format!("t{t}-{step}"))],
                            &rejoin(1, 16, 16, 8),
                        );
                        assert_eq!(v[index], format!("t{t}-{step}"));
                    }
                    (t, v)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (t, v) in &results {
        let mut model: Vec<String> = (0..64).map(|i| i.to_string()).collect();
        for step in 0..10 {
            model[(t * 16 + step * 5) % 64] = format!("t{t}-{step}");
        }
        check(v, &model);
    }
    check(&base, &(0..64).map(|i| i.to_string()).collect::<Vec<_>>());

    // A vector moved to another thread and dropped there.
    let moved = results[0].1.clone();
    let handle = thread::spawn(move || moved.iter().map(String::len).sum::<usize>());
    let total: usize = results[0].1.iter().map(String::len).sum();
    assert_eq!(handle.join().unwrap(), total);
}

// ---------------------------------------------------------------------------
// Randomized model test
// ---------------------------------------------------------------------------

type Version<const G: usize> = (FragmentedVec<String, G>, Vec<String>);

fn random_batch(rng: &mut Rng, len: usize, tag: usize) -> Vec<(usize, String)> {
    if len == 0 {
        return Vec::new();
    }
    let mut indexes: Vec<usize> = match rng.below(12) {
        0 => Vec::new(),
        1 => (0..len).collect(),
        2 | 3 => {
            let start = rng.below(len);
            let end = (start + 2 + rng.below(5)).min(len);
            (start..end).collect()
        }
        _ => (0..1 + rng.below(4)).map(|_| rng.below(len)).collect(),
    };
    indexes.sort_unstable();
    indexes.dedup();
    // Updates may arrive in any order.
    if rng.chance(1, 2) {
        indexes.reverse();
    }
    indexes
        .into_iter()
        .map(|index| (index, format!("s{tag}-{index}")))
        .collect()
}

fn random_rejoin(rng: &mut Rng) -> Rejoin {
    let max_window = [16, 32, 64][rng.below(3)];
    Rejoin {
        min_age: 2 + rng.below(2) as u64,
        max_window,
        budget: max_window.max([16, 32, 64][rng.below(3)]),
        sparsity: [4, 8, 16, 32][rng.below(4)],
    }
}

fn derive_step<const G: usize>(rng: &mut Rng, (v, model): &Version<G>, tag: usize) -> Version<G> {
    let batch = random_batch(rng, v.len(), tag);
    let mut next_model = model.clone();
    for (index, value) in &batch {
        next_model[*index] = value.clone();
    }
    let touched: BTreeSet<usize> = batch.iter().map(|(index, _)| index / G).collect();
    let next = if rng.chance(1, 2) {
        v.with_replaced_and_rejoined(batch, &random_rejoin(rng))
    } else {
        let next = v.with_replaced(batch);
        for i in 0..v.len() {
            if !touched.contains(&(i / G)) {
                assert!(ptr::eq(&v[i], &next[i]), "index {i} was not shared");
            }
        }
        next
    };
    check(&next, &next_model);
    (next, next_model)
}

fn run_model<const G: usize>(part_lens: &[usize], seed: u64) {
    let steps = if cfg!(miri) { 25 } else { 3000 };
    let mut rng = Rng::new(seed);
    let mut own_parts: Vec<Version<G>> = part_lens
        .iter()
        .enumerate()
        .map(|(p, &len)| {
            let model: Vec<String> = (0..len).map(|i| format!("p{p}-{i}")).collect();
            (FragmentedVec::from(model.clone()), model)
        })
        .collect();
    let initial = if own_parts.len() == 1 {
        own_parts[0].0.clone()
    } else {
        own_parts
            .iter()
            .fold(FragmentedVec::new(), |acc, (v, _)| acc.with_appended(v))
    };
    let initial_model: Vec<String> = own_parts.iter().flat_map(|(_, m)| m.clone()).collect();
    check(&initial, &initial_model);
    let mut live: VecDeque<Version<G>> = VecDeque::from([(initial, initial_model)]);

    for step in 0..steps {
        if rng.chance(1, 12) {
            // A short-lived fork of an older version.
            let base = rng.below(live.len());
            let mut fork = live[base].clone();
            for _ in 0..1 + rng.below(3) {
                fork = derive_step(&mut rng, &fork, step);
            }
            drop(fork);
        }

        let latest = live.back().unwrap();
        let next = if own_parts.len() > 1 && rng.chance(1, 8) {
            let k = rng.below(own_parts.len());
            if !rng.chance(1, 4) {
                own_parts[k] = derive_step(&mut rng, &own_parts[k], step);
            }
            let (own, own_model) = &own_parts[k];
            let range = latest.0.part_range(k);
            assert_eq!(range.len(), part_lens[k]);
            let next = latest.0.with_replaced_part(k, own);
            let mut model = latest.1.clone();
            model[range.clone()].clone_from_slice(own_model);
            for i in 0..latest.0.len() {
                if range.contains(&i) {
                    assert!(ptr::eq(&next[i], &own[i - range.start]));
                } else {
                    assert!(ptr::eq(&next[i], &latest.0[i]));
                }
            }
            (next, model)
        } else {
            derive_step(&mut rng, latest, step)
        };
        assert_eq!(next.0.part_count(), part_lens.len());
        live.push_back(next);
        if live.len() > 4 {
            live.pop_front();
        }

        for (v, model) in &live {
            check(v, model);
        }
        for (v, model) in &own_parts {
            check(v, model);
        }
    }
}

fn aligned(len: usize, group: usize) -> usize {
    len.div_ceil(group) * group
}

#[test]
fn model_group_1_one_part() {
    run_model::<1>(&[70], 1);
}

#[test]
fn model_group_1_three_parts() {
    run_model::<1>(&[23, 17, 30], 2);
}

#[test]
fn model_group_2_one_part() {
    run_model::<2>(&[69], 3);
}

#[test]
fn model_group_2_three_parts() {
    run_model::<2>(&[aligned(23, 2), aligned(17, 2), 31], 4);
}

#[test]
fn model_group_3_one_part() {
    run_model::<3>(&[70], 5);
}

#[test]
fn model_group_3_three_parts() {
    run_model::<3>(&[aligned(23, 3), aligned(17, 3), 31], 6);
}

#[test]
fn model_group_16_one_part() {
    run_model::<16>(&[70], 7);
}

#[test]
fn model_group_16_three_parts() {
    run_model::<16>(&[aligned(23, 16), 16, 30], 8);
}
