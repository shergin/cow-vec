use std::fmt;
use std::iter::FusedIterator;
use std::ops::{Index, Range};
use std::sync::Arc;

/// When a copy joins pieces back together.
///
/// Every copy that replaces elements cuts pieces, so a vector that is
/// copied again and again turns into many small pieces. Joining copies
/// the values of several neighbouring pieces into one new allocation,
/// which restores contiguous memory at the price of cloning those values.
///
/// Only *settled* pieces are joined: pieces whose values were not
/// replaced for the last [`min_age`](Self::min_age) copies. Elements that
/// keep changing are left alone, because the next copy would cut them out
/// again.
///
/// Age is counted per part, in copies that replaced an element of that
/// part, and a copy joins pieces only in the parts it replaces elements
/// in. A copy that replaces nothing joins nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rejoin {
    /// A piece is settled once its part was copied this many times
    /// after the copy that produced the piece's newest value. Must be at
    /// least 1.
    pub min_age: u64,
    /// The largest number of elements one joined piece may hold. Must be
    /// at least 1.
    pub max_window: usize,
    /// The largest number of elements a single copy clones in order to
    /// join pieces, over all the parts it touches (they are served in
    /// order). Must not be less than `max_window`. Work that does not fit
    /// is picked up by the next copy, from where this one stopped.
    pub budget: usize,
    /// Neighbouring settled pieces are joined only when that removes at
    /// least one piece for every `sparsity` elements cloned. A larger
    /// value joins more eagerly. Must be at least 1.
    ///
    /// For the same reason a piece longer than `sparsity` is never the
    /// first or the last piece of a join: cloning it would cost more
    /// than getting rid of one piece is worth. It is swallowed when it
    /// sits between enough small ones; when it does not, the small
    /// pieces on each side of it are joined on their own.
    pub sparsity: usize,
}

impl Rejoin {
    fn validate(&self) {
        assert!(self.min_age > 0, "Rejoin::min_age must be at least 1");
        assert!(self.max_window > 0, "Rejoin::max_window must be at least 1");
        assert!(self.sparsity > 0, "Rejoin::sparsity must be at least 1");
        assert!(
            self.max_window <= self.budget,
            "Rejoin::budget must not be less than Rejoin::max_window"
        );
    }
}

impl Default for Rejoin {
    fn default() -> Self {
        Self {
            min_age: 64,
            max_window: 4096,
            budget: 4096,
            sparsity: 32,
        }
    }
}

/// A contiguous run of elements inside one shared allocation.
struct Piece<T> {
    /// The allocation holding the values. Several pieces, in this and in
    /// other vectors, may point into the same allocation.
    owner: Arc<[T]>,
    /// Position of the piece's first value inside `owner`.
    offset: usize,
    /// Index of the piece's first value, relative to its part.
    start: usize,
    len: usize,
    /// The part's generation when the newest value of this piece was
    /// written.
    born: u64,
}

impl<T> Clone for Piece<T> {
    fn clone(&self) -> Self {
        Self {
            owner: Arc::clone(&self.owner),
            ..*self
        }
    }
}

impl<T> Piece<T> {
    #[inline]
    fn values(&self) -> &[T] {
        &self.owner[self.offset..self.offset + self.len]
    }

    /// The sub-range of this piece covering the part-relative indexes
    /// `from..to`. Shares the allocation: nothing is copied and no value
    /// changes its address.
    fn view(&self, from: usize, to: usize) -> Self {
        Self {
            owner: Arc::clone(&self.owner),
            offset: self.offset + (from - self.start),
            start: from,
            len: to - from,
            born: self.born,
        }
    }
}

/// One vector that was built from values, as it sits inside a (possibly
/// concatenated) `PieceVec`. A part keeps its own clock, so the ages
/// of its pieces mean the same thing wherever the part is placed.
struct Part<T> {
    /// Index of the part's first element in the whole vector.
    start: usize,
    len: usize,
    /// The pieces in index order. Together they hold every element of
    /// the part exactly once. Shared with every copy that did not replace
    /// an element of this part.
    pieces: Arc<Vec<Piece<T>>>,
    /// How many copies replaced elements of this part since it was built.
    generation: u64,
    /// Part-relative index where the next search for pieces to join
    /// starts.
    cursor: usize,
}

impl<T> Clone for Part<T> {
    fn clone(&self) -> Self {
        Self {
            pieces: Arc::clone(&self.pieces),
            ..*self
        }
    }
}

/// An immutable vector whose copies share contiguous pieces.
///
/// A `PieceVec` is built from all of its values at once and never
/// changes afterwards. The only way to "write" is to ask for a copy with
/// some elements replaced ([`with_replaced`](Self::with_replaced)). The copy
/// shares every untouched element with the original:
///
/// ```text
/// built:        [ a b c d e f g h ]                    one piece
/// replace d:    [ a b c ] [ D ] [ e f g h ]            views + one new value
/// replace g:    [ a b c ] [ D ] [ e f ] [ G ] [ h ]
/// ```
///
/// The pieces left and right of a replaced element are *views* into the
/// allocation they already lived in, so no other value is copied, moved or
/// touched, and values that do not change stay contiguous in memory.
///
/// Memory is released allocation by allocation, with no arena and nothing
/// to compact: an allocation is freed as soon as no piece of any live
/// vector points into it. A replaced value that had a piece of its own
/// therefore dies with the last vector that can see it. A replaced value
/// that sits inside a larger allocation, such as the one the vector was
/// built in or one made by a join, stays there until the neighbours that
/// keep that allocation alive are replaced or rejoined as well.
///
/// # Reading
///
/// Every vector carries one raw pointer per element (per group, see below),
/// so an indexed read is one load from that list and one dereference, with
/// no search and no data-dependent branch. [`get`](Self::get) adds only the
/// bounds check; [`get_unchecked`](Self::get_unchecked) has no branch at
/// all. Iteration walks the pieces, which are plain slices
/// ([`pieces`](Self::pieces)).
///
/// # What a copy costs
///
/// A copy that replaces elements copies the pointer list (8 bytes per
/// group, so per element by default), rebuilds the piece list of the
/// parts it touches, and allocates the replaced values. It does not depend
/// on how many elements are *not* replaced beyond that pointer copy.
/// [`Clone`] is O(1).
///
/// # Groups
///
/// `GROUP` trades the size of the pointer list against copying. With the
/// default of 1 there is a pointer per element and a replaced element
/// becomes a piece of its own. With `GROUP = n` there is one pointer per
/// `n` consecutive elements, so the list (and its copy) is `n` times
/// smaller, and replacing an element clones the other elements of its group
/// into the new piece. Reads stay one load and one dereference. Powers
/// of two keep the index arithmetic to a shift and a mask.
///
/// # Rejoining
///
/// Every copy cuts pieces, so a long chain of copies ends up with many
/// of them. [`with_replaced_and_rejoined`](Self::with_replaced_and_rejoined)
/// additionally joins pieces that have not changed for a while; see
/// [`Rejoin`].
///
/// # Parts
///
/// Several vectors can be placed behind one index space with
/// [`with_appended`](Self::with_appended), and one of them swapped for a
/// newer version with [`with_replaced_part`](Self::with_replaced_part).
/// Both share the pieces of their inputs: only pointers are copied.
///
/// # Example
///
/// ```
/// use cow_vec::PieceVec;
///
/// let base: PieceVec<String> =
///     ["a", "b", "c", "d"].into_iter().map(String::from).collect();
/// let next = base.with_replaced([(2, String::from("C"))]);
///
/// assert_eq!(base[2], "c");
/// assert_eq!(next[2], "C");
/// // Untouched elements are the very same values, not copies.
/// assert!(std::ptr::eq(&base[0], &next[0]));
/// assert_eq!(next.piece_count(), 3);
/// ```
pub struct PieceVec<T, const GROUP: usize = 1> {
    /// First entry of `table`, cached so that a read is a single load.
    pointers: *const *const T,
    len: usize,
    /// The address of the first element of every group, across all parts.
    table: Arc<Vec<*const T>>,
    parts: Arc<[Part<T>]>,
}

// SAFETY: The raw pointers point into allocations owned by the pieces of
// `parts`, which the vector keeps alive, and into `table`. Nothing is ever
// written through them: values are immutable once a piece exists, and
// only `&T` is handed out. So sharing or sending the vector is as safe as
// sharing or sending the `Arc<[T]>` allocations themselves.
unsafe impl<T: Send + Sync, const GROUP: usize> Send for PieceVec<T, GROUP> {}
unsafe impl<T: Send + Sync, const GROUP: usize> Sync for PieceVec<T, GROUP> {}

impl<T, const GROUP: usize> Clone for PieceVec<T, GROUP> {
    /// O(1): shares the pointer list and the pieces.
    fn clone(&self) -> Self {
        Self {
            pointers: self.pointers,
            len: self.len,
            table: Arc::clone(&self.table),
            parts: Arc::clone(&self.parts),
        }
    }
}

impl<T, const GROUP: usize> Default for PieceVec<T, GROUP> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const GROUP: usize> PieceVec<T, GROUP> {
    /// Compile-time check; referenced by every constructor.
    const GROUP_IS_NOT_ZERO: () = assert!(GROUP > 0, "GROUP must be at least 1");

    fn from_parts(table: Vec<*const T>, parts: Vec<Part<T>>, len: usize) -> Self {
        #[allow(clippy::let_unit_value)]
        let () = Self::GROUP_IS_NOT_ZERO;
        debug_assert_eq!(table.len(), len.div_ceil(GROUP));
        let table = Arc::new(table);
        Self {
            pointers: table.as_ptr(),
            len,
            table,
            parts: parts.into(),
        }
    }

    /// Creates an empty vector with no parts. It is the starting point for
    /// [`with_appended`](Self::with_appended).
    pub fn new() -> Self {
        Self::from_parts(Vec::new(), Vec::new(), 0)
    }

    /// Returns the number of elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the vector holds no elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns a reference to the element at `index`, or `None` if it is
    /// out of bounds.
    #[inline]
    pub fn get(&self, index: usize) -> Option<&T> {
        if index < self.len {
            // SAFETY: `index` is in bounds.
            Some(unsafe { self.get_unchecked(index) })
        } else {
            None
        }
    }

    /// Returns a reference to the element at `index` without a bounds
    /// check: one load from the pointer list and one dereference, and no
    /// branch.
    ///
    /// # Safety
    /// `index` must be less than [`len`](Self::len).
    #[inline]
    pub unsafe fn get_unchecked(&self, index: usize) -> &T {
        debug_assert!(index < self.len);
        // SAFETY: The list has an entry for every group, each entry points
        // at the first element of a group whose values live as long as
        // `self`, and `index` is in bounds per the caller.
        unsafe { &*(*self.pointers.add(index / GROUP)).add(index % GROUP) }
    }

    /// Returns an iterator over the elements, in index order.
    pub fn iter(&self) -> PieceVecIter<'_, T> {
        PieceVecIter {
            parts: self.parts.iter(),
            pieces: Default::default(),
            values: Default::default(),
            remaining: self.len,
        }
    }

    /// Returns the elements as contiguous slices, in index order.
    ///
    /// This is the fastest way to read everything: elements that were never
    /// replaced come back as long slices of one allocation.
    pub fn pieces(&self) -> impl Iterator<Item = &[T]> + '_ {
        self.parts
            .iter()
            .flat_map(|part| part.pieces.iter().map(Piece::values))
    }

    /// Returns the number of pieces the elements are stored in.
    pub fn piece_count(&self) -> usize {
        self.parts.iter().map(|part| part.pieces.len()).sum()
    }

    /// Returns the number of vectors this one was put together from with
    /// [`with_appended`](Self::with_appended). A vector built from values
    /// is one part.
    pub fn part_count(&self) -> usize {
        self.parts.len()
    }

    /// Returns the indexes that the part at `part` occupies.
    ///
    /// # Panics
    /// Panics if `part >= part_count()`.
    pub fn part_range(&self, part: usize) -> Range<usize> {
        let part = &self.parts[part];
        part.start..part.start + part.len
    }

    /// Returns the vector with the parts of `other` placed after the
    /// elements of this one.
    ///
    /// Shares the pieces of both: only the pointer lists are copied.
    ///
    /// # Panics
    /// Panics if `GROUP > 1` and the length of this vector is not a multiple
    /// of `GROUP`, because the groups of `other` would no longer line up
    /// with the pointer list.
    pub fn with_appended(&self, other: &Self) -> Self {
        assert!(
            self.len % GROUP == 0,
            "the length ({}) must be a multiple of GROUP ({GROUP}) to append to it",
            self.len
        );
        let mut table = Vec::with_capacity(self.table.len() + other.table.len());
        table.extend_from_slice(&self.table);
        table.extend_from_slice(&other.table);
        let parts = self
            .parts
            .iter()
            .cloned()
            .chain(other.parts.iter().map(|part| Part {
                start: self.len + part.start,
                ..part.clone()
            }))
            .collect();
        Self::from_parts(table, parts, self.len + other.len)
    }

    /// Returns the vector in which `other` takes the place of the part at
    /// `part`.
    ///
    /// `other` must be a single part of the same length, typically a newer
    /// copy of the vector that was appended there. Its pieces are
    /// shared: only the pointer list is copied.
    ///
    /// # Panics
    /// Panics if `part >= part_count()`, if `other` is not exactly one part,
    /// or if the lengths differ.
    pub fn with_replaced_part(&self, part: usize, other: &Self) -> Self {
        let old = &self.parts[part];
        assert_eq!(other.parts.len(), 1, "the replacement must be one part");
        assert_eq!(old.len, other.len, "a part must keep its length");
        let new = &other.parts[0];
        if Arc::ptr_eq(&old.pieces, &new.pieces) {
            return self.clone();
        }

        let first = old.start / GROUP;
        let last = first + other.table.len();
        let mut table = Vec::with_capacity(self.table.len());
        table.extend_from_slice(&self.table[..first]);
        table.extend_from_slice(&other.table);
        table.extend_from_slice(&self.table[last..]);
        let mut parts: Vec<Part<T>> = self.parts.to_vec();
        parts[part] = Part {
            start: old.start,
            ..new.clone()
        };
        Self::from_parts(table, parts, self.len)
    }
}

impl<T: Clone, const GROUP: usize> PieceVec<T, GROUP> {
    /// Returns a copy of this vector in which every value of `updates`
    /// takes the place of the element at its index.
    ///
    /// The updates may come in any order. With `GROUP = 1` each replaced
    /// element becomes a piece of its own and no other value is cloned;
    /// with a larger `GROUP` the rest of its group is cloned into the new
    /// piece. Everything else is shared with `self`, which is left
    /// untouched. An empty `updates` gives back a clone of `self`.
    ///
    /// # Panics
    /// Panics if an index is out of bounds or appears more than once.
    pub fn with_replaced<I>(&self, updates: I) -> Self
    where
        I: IntoIterator<Item = (usize, T)>,
    {
        self.derive(updates.into_iter().collect(), None)
    }

    /// Like [`with_replaced`](Self::with_replaced), and additionally joins
    /// settled pieces of the parts it touches, as `rejoin` describes.
    ///
    /// Use it for the copies that live on; a copy that is about to be
    /// thrown away gains nothing from the extra work.
    ///
    /// # Panics
    /// Panics as `with_replaced` does, and if `rejoin.min_age`,
    /// `rejoin.max_window` or `rejoin.sparsity` is zero, or `rejoin.budget`
    /// is less than `rejoin.max_window`.
    pub fn with_replaced_and_rejoined<I>(&self, updates: I, rejoin: &Rejoin) -> Self
    where
        I: IntoIterator<Item = (usize, T)>,
    {
        rejoin.validate();
        self.derive(updates.into_iter().collect(), Some(rejoin))
    }

    /// Copies the elements into a `Vec`.
    pub fn to_vec(&self) -> Vec<T> {
        let mut values = Vec::with_capacity(self.len);
        for slice in self.pieces() {
            values.extend_from_slice(slice);
        }
        values
    }

    fn derive(&self, mut updates: Vec<(usize, T)>, rejoin: Option<&Rejoin>) -> Self {
        if updates.is_empty() {
            return self.clone();
        }
        updates.sort_unstable_by_key(|(index, _)| *index);
        assert!(
            updates.windows(2).all(|pair| pair[0].0 < pair[1].0),
            "an index must not be replaced twice in one copy"
        );
        let last = updates[updates.len() - 1].0;
        assert!(
            last < self.len,
            "index out of bounds: the len is {} but the index is {last}",
            self.len
        );

        let mut table: Vec<*const T> = Vec::clone(&self.table);
        let mut updates = updates.into_iter().peekable();
        let mut parts = Vec::with_capacity(self.parts.len());
        // Elements this copy may still clone to join pieces.
        let mut budget = rejoin.map_or(0, |rejoin| rejoin.budget);
        for part in self.parts.iter() {
            let end = part.start + part.len;
            if updates.peek().is_some_and(|(index, _)| *index < end) {
                let groups = &mut table[part.start / GROUP..];
                parts.push(part.derive::<GROUP>(&mut updates, groups, rejoin, &mut budget));
            } else {
                parts.push(part.clone());
            }
        }
        Self::from_parts(table, parts, self.len)
    }
}

impl<T: Clone> Part<T> {
    /// Returns the next version of this part: the updates that fall into it
    /// are taken from `updates` and applied, and `groups`, the slice of the
    /// pointer list that starts at this part's first group, is patched to
    /// match. Joining, if asked for, draws on `budget`.
    fn derive<const GROUP: usize>(
        &self,
        updates: &mut std::iter::Peekable<std::vec::IntoIter<(usize, T)>>,
        groups: &mut [*const T],
        rejoin: Option<&Rejoin>,
        budget: &mut usize,
    ) -> Self {
        let generation = self.generation + 1;
        let mut pieces = Vec::with_capacity(self.pieces.len() + 2 * updates.len());
        for piece in self.pieces.iter() {
            let end = piece.start + piece.len;
            // First index of this piece that is not yet in `pieces`.
            let mut kept = piece.start;
            while let Some((index, _)) = updates.peek() {
                let local = *index - self.start;
                if local >= end {
                    break;
                }
                // Pieces begin and end on group boundaries (or at the
                // end of the part), so the group lies inside this one.
                let group_start = local - local % GROUP;
                let group_end = (group_start + GROUP).min(self.len);
                debug_assert!(kept <= group_start && group_end <= end);
                if group_start > kept {
                    pieces.push(piece.view(kept, group_start));
                }
                let old = &piece.values()[group_start - piece.start..group_end - piece.start];
                let owner: Arc<[T]> = old
                    .iter()
                    .enumerate()
                    .map(|(slot, old_value)| {
                        let wanted = self.start + group_start + slot;
                        match updates.next_if(|(index, _)| *index == wanted) {
                            Some((_, value)) => value,
                            None => old_value.clone(),
                        }
                    })
                    .collect();
                groups[group_start / GROUP] = owner.as_ptr();
                pieces.push(Piece {
                    owner,
                    offset: 0,
                    start: group_start,
                    len: group_end - group_start,
                    born: generation,
                });
                kept = group_end;
            }
            if kept == piece.start {
                pieces.push(piece.clone());
            } else if kept < end {
                pieces.push(piece.view(kept, end));
            }
        }

        let mut cursor = self.cursor;
        if let Some(rejoin) = rejoin {
            let mut joiner = Joiner::<T, GROUP> {
                groups,
                generation,
                cursor: self.cursor,
                rejoin,
                budget,
                out: Vec::with_capacity(pieces.len()),
                window: Vec::new(),
                window_len: 0,
                run: Vec::new(),
                run_len: 0,
                unpaid: None,
            };
            for piece in pieces {
                joiner.push(piece);
            }
            (pieces, cursor) = joiner.finish();
        }

        Self {
            start: self.start,
            len: self.len,
            pieces: Arc::new(pieces),
            generation,
            cursor,
        }
    }
}

/// Joins neighbouring settled pieces while a part's piece list is
/// being rebuilt.
struct Joiner<'a, T, const GROUP: usize> {
    /// The pointer list, from the part's first group on.
    groups: &'a mut [*const T],
    generation: u64,
    /// Pieces that start before this index are skipped in this pass.
    cursor: usize,
    rejoin: &'a Rejoin,
    /// Elements the copy may still clone, shared by all its parts.
    budget: &'a mut usize,
    out: Vec<Piece<T>>,
    /// Consecutive settled pieces that are not in `out` yet.
    window: Vec<Piece<T>>,
    window_len: usize,
    /// The pieces of the window that are about to become one piece.
    run: Vec<Piece<T>>,
    run_len: usize,
    /// Start of the first window worth joining that the budget did not
    /// cover. Once set, the rest of the pass only copies pieces over.
    unpaid: Option<usize>,
}

impl<T: Clone, const GROUP: usize> Joiner<'_, T, GROUP> {
    fn push(&mut self, piece: Piece<T>) {
        let can_join = self.unpaid.is_none()
            && piece.start >= self.cursor
            && self.generation - piece.born >= self.rejoin.min_age
            && piece.len <= self.rejoin.max_window;
        if !can_join || self.window_len + piece.len > self.rejoin.max_window {
            self.close_window();
        }
        // Closing the window can run out of budget, which ends all joining.
        // A large piece does not open a window: see `Rejoin::sparsity`.
        let opens_with_large = self.window.is_empty() && piece.len > self.rejoin.sparsity;
        if can_join && self.unpaid.is_none() && !opens_with_large {
            self.window_len += piece.len;
            self.window.push(piece);
        } else {
            self.out.push(piece);
        }
    }

    /// Moves the window to `out`, joining what is worth joining.
    ///
    /// Large pieces at the end of the window stay as they are, as they
    /// do at its start. The rest becomes one piece if that is worth its
    /// cost. If it is not, the large pieces inside the window stay too,
    /// and each stretch of small pieces between them is judged alone.
    fn close_window(&mut self) {
        let sparsity = self.rejoin.sparsity;
        let mut window = std::mem::take(&mut self.window);
        let mut end = window.len();
        while end > 0 && window[end - 1].len > sparsity {
            end -= 1;
        }
        let len: usize = window[..end].iter().map(|piece| piece.len).sum();
        let whole = Self::is_worth_joining(end, len, sparsity);
        for (position, piece) in window.drain(..).enumerate() {
            if position >= end || (!whole && piece.len > sparsity) {
                self.close_run();
                self.out.push(piece);
            } else {
                self.run_len += piece.len;
                self.run.push(piece);
            }
        }
        self.close_run();
        // Hands the emptied buffer back, so the next window reuses it.
        self.window = window;
        self.window_len = 0;
    }

    /// Whether replacing `count` pieces holding `len` elements by one is
    /// worth cloning those elements.
    fn is_worth_joining(count: usize, len: usize, sparsity: usize) -> bool {
        count > 1 && (count - 1) * sparsity >= len
    }

    /// Moves the run to `out`: as one new piece if joining it is worth
    /// its cost and the budget allows it, unchanged otherwise.
    fn close_run(&mut self) {
        let worth_it = Self::is_worth_joining(self.run.len(), self.run_len, self.rejoin.sparsity);
        if worth_it && self.run_len > *self.budget && self.unpaid.is_none() {
            self.unpaid = Some(self.run[0].start);
        }
        if worth_it && self.unpaid.is_none() {
            let start = self.run[0].start;
            let mut values = Vec::with_capacity(self.run_len);
            let mut born = 0;
            for piece in self.run.drain(..) {
                values.extend_from_slice(piece.values());
                // The joined piece is as old as its newest value, so it
                // is settled right away and can take part in a later join.
                born = born.max(piece.born);
            }
            let owner: Arc<[T]> = Arc::from(values);
            let first = owner.as_ptr();
            let group_count = self.run_len.div_ceil(GROUP);
            for (group, entry) in self.groups[start / GROUP..][..group_count]
                .iter_mut()
                .enumerate()
            {
                *entry = first.wrapping_add(group * GROUP);
            }
            self.out.push(Piece {
                owner,
                offset: 0,
                start,
                len: self.run_len,
                born,
            });
            *self.budget -= self.run_len;
        } else {
            self.out.append(&mut self.run);
        }
        self.run_len = 0;
    }

    /// Returns the pieces and the index where the next pass starts: at
    /// the window this pass could not afford, or back at the beginning if it
    /// got through everything.
    fn finish(mut self) -> (Vec<Piece<T>>, usize) {
        self.close_window();
        (self.out, self.unpaid.unwrap_or(0))
    }
}

impl<T, const GROUP: usize> From<Vec<T>> for PieceVec<T, GROUP> {
    /// Builds a vector of one part holding `values` in a single piece.
    fn from(values: Vec<T>) -> Self {
        let len = values.len();
        let owner: Arc<[T]> = Arc::from(values);
        let table = owner.chunks(GROUP.max(1)).map(<[T]>::as_ptr).collect();
        let pieces = if len == 0 {
            Vec::new()
        } else {
            vec![Piece {
                owner,
                offset: 0,
                start: 0,
                len,
                born: 0,
            }]
        };
        let part = Part {
            start: 0,
            len,
            pieces: Arc::new(pieces),
            generation: 0,
            cursor: 0,
        };
        Self::from_parts(table, vec![part], len)
    }
}

impl<T, const GROUP: usize> FromIterator<T> for PieceVec<T, GROUP> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        Self::from(iter.into_iter().collect::<Vec<T>>())
    }
}

impl<T, const GROUP: usize> Index<usize> for PieceVec<T, GROUP> {
    type Output = T;

    /// Returns a reference to the element at `index`.
    ///
    /// # Panics
    /// Panics if `index >= len()`.
    #[inline]
    fn index(&self, index: usize) -> &T {
        if index >= self.len {
            index_out_of_bounds(self.len, index);
        }
        // SAFETY: `index` is in bounds.
        unsafe { self.get_unchecked(index) }
    }
}

/// The failure path of `Index`, kept out of line so that the check on the
/// read path is a compare and a jump that is never taken.
#[cold]
#[inline(never)]
#[track_caller]
fn index_out_of_bounds(len: usize, index: usize) -> ! {
    panic!("index out of bounds: the len is {len} but the index is {index}")
}

impl<T: fmt::Debug, const GROUP: usize> fmt::Debug for PieceVec<T, GROUP> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl<T: PartialEq, const GROUP: usize> PartialEq for PieceVec<T, GROUP> {
    /// Compares element by element; how the vectors are cut into pieces does not
    /// matter.
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.iter().eq(other.iter())
    }
}

impl<T: Eq, const GROUP: usize> Eq for PieceVec<T, GROUP> {}

impl<'a, T, const GROUP: usize> IntoIterator for &'a PieceVec<T, GROUP> {
    type Item = &'a T;
    type IntoIter = PieceVecIter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// An iterator over the elements of a [`PieceVec`].
///
/// Walks the pieces as slices, so it reads contiguous memory wherever
/// the vector has it.
pub struct PieceVecIter<'a, T> {
    parts: std::slice::Iter<'a, Part<T>>,
    pieces: std::slice::Iter<'a, Piece<T>>,
    values: std::slice::Iter<'a, T>,
    remaining: usize,
}

impl<T> Clone for PieceVecIter<'_, T> {
    fn clone(&self) -> Self {
        Self {
            parts: self.parts.clone(),
            pieces: self.pieces.clone(),
            values: self.values.clone(),
            remaining: self.remaining,
        }
    }
}

impl<'a, T> Iterator for PieceVecIter<'a, T> {
    type Item = &'a T;

    #[inline]
    fn next(&mut self) -> Option<&'a T> {
        loop {
            if let Some(value) = self.values.next() {
                self.remaining -= 1;
                return Some(value);
            }
            if let Some(piece) = self.pieces.next() {
                self.values = piece.values().iter();
                continue;
            }
            self.pieces = self.parts.next()?.pieces.iter();
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }

    #[inline]
    fn count(self) -> usize {
        self.remaining
    }

    /// Folds slice by slice, which is what makes `for_each` and friends as
    /// fast as walking the pieces by hand.
    fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, &'a T) -> B,
    {
        let mut accumulator = self.values.fold(init, &mut f);
        for piece in self.pieces {
            accumulator = piece.values().iter().fold(accumulator, &mut f);
        }
        for part in self.parts {
            for piece in part.pieces.iter() {
                accumulator = piece.values().iter().fold(accumulator, &mut f);
            }
        }
        accumulator
    }
}

impl<T> ExactSizeIterator for PieceVecIter<'_, T> {}

impl<T> FusedIterator for PieceVecIter<'_, T> {}
