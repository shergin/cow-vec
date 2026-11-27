# cow_vec

[![CI](https://github.com/shergin/cow-vec/actions/workflows/ci.yml/badge.svg)](https://github.com/shergin/cow-vec/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/cow_vec.svg)](https://crates.io/crates/cow_vec)
[![docs.rs](https://img.shields.io/docsrs/cow_vec)](https://docs.rs/cow_vec)

Clone a vector in constant time. When that clone starts writing, you copy
pointers — never the elements themselves.

You get three types. Two of them, `CowVec` and `PagedVec`, are growable,
mutable vectors that behave the same from the outside and disagree about
what happens the first time a clone writes. The third, `PieceVec`, is
a fixed-length, immutable vector whose only write is "give me a copy with
these indexes replaced":

| | `CowVec<T>` | `PagedVec<T>` | `PieceVec<T, GROUP>` |
|---|---|---|---|
| Layout | one flat pointer array | pointer pages behind a small root table | one flat pointer array over shared contiguous slices |
| Values live in | bump arenas | bump arenas | the allocation they were built in, or one of their own once replaced |
| `clone()` | O(1) | O(1) | O(1) |
| First mutation after clone | copies the whole pointer array | copies the root table + touched pages | no mutation; `with_replaced` copies the pointer array |
| Diverge 50 elements of 4M | ~32 MB copied | ~0.4 MB copied | ~32 MB copied (divided by `GROUP`) |
| Indexed access | 1 pointer hop | 2 pointer hops (root stays in cache) | 1 pointer hop |
| `pop` / `truncate` after clone | copies the kept prefix (`clear`: nothing) | copies nothing | fixed length |
| Replaced values freed | at the next compaction | at the next compaction | when the last vector that can see them is dropped |
| Extras | `sort`/`dedup`/`binary_search`, `append`, `split_off`, `splice`, `as_slice` | `sort`, `append` (shares whole pages), `insert`/`remove`/`splice`, `swap` | `pieces`, `with_appended`/`with_replaced_part`, rejoining pieces |

**CowVec** is the one you want when clones rarely write — or they rewrite
everything at once — and most of the time you are just reading. **PagedVec**
is for the other life: you keep deriving new versions from old ones.
Version chains, undo history, branch-and-discard search. Code that does
not want to decide can be generic over the **`CowVector`** trait, which
names the API the two have in common.

**PieceVec** is for data that is built once and then only ever
re-derived: every version replaces a small part, most of it almost never
changes, and old versions are dropped as new ones arrive. Values that do
not change stay contiguous in the allocation they were built in, so scans
read plain slices, and replaced values are freed by reference counting, so
a long-running chain with a sliding window of live versions needs no
arena and no compaction. It does not implement `CowVector`; see
[PieceVec](#piecevec) below.

## Quick start

```rust
use cow_vec::CowVec;

let base = CowVec::from(vec![
    String::from("alpha"),
    String::from("beta"),
    String::from("gamma"),
]);

// Instant. Shares storage and structure with `base`.
let mut branch = base.clone();

// Only `branch` sees this. The Strings in `base` are never cloned.
branch.set(1, String::from("BETA"));
branch.make_mut(2).push_str("!");

assert_eq!(base.to_vec(), ["alpha", "beta", "gamma"]);
assert_eq!(branch.to_vec(), ["alpha", "BETA", "gamma!"]);
```

`PagedVec` has the same API. It starts earning its keep once versions
chain:

```rust
use cow_vec::PagedVec;

let mut versions: Vec<PagedVec<u64>> = vec![(0..100_000).collect()];

// Each generation: clone the last version, poke a couple of elements.
// You pay for the root table plus one 8 KB page per page you touch —
// not the whole vector.
for gen in 1..10 {
    let mut next = versions.last().unwrap().clone();
    next.set(50_000, gen);
    next.set(99_999, gen);
    versions.push(next);
}

assert_eq!(versions[0][50_000], 50_000); // every version is still intact
assert_eq!(versions[9][50_000], 9);
```

A nice side effect of the pointer representation: sorting a `CowVec` of
megabyte-sized structs shuffles 8-byte pointers. The structs stay put.

```rust
use cow_vec::CowVec;

let mut vec = CowVec::from(vec![
    String::from("pear"),
    String::from("apple"),
    String::from("plum"),
]);
vec.sort_by(|a, b| a.cmp(b)); // permutes pointers only
assert_eq!(vec.to_vec(), ["apple", "pear", "plum"]);
```

Concatenation is the same story — pointers move, elements don't:

```rust
use cow_vec::CowVec;

let mut a = CowVec::from(vec![1, 2]);
let b = CowVec::from(vec![3, 4]);
a.append(&b); // b's storage stays alive; nothing is cloned
assert_eq!(a, vec![1, 2, 3, 4]);
```

## Choosing a container (including someone else's)

You clone a lot and mutate a little. Here is the honest lineup:

| | clone | diverge k of n elements | access | reclaims memory | unsafe-free |
|---|---|---|---|---|---|
| `Vec<T>` | deep copy | (clone is the cost) | contiguous, fastest | yes | yes |
| `Arc<Vec<T>>` + `make_mut` | O(1) | **clones all n elements** | contiguous, fastest | yes | yes |
| `Arc<Vec<Arc<T>>>` + `make_mut` | O(1) | n Arc bumps + k allocs | 1 hop | per element | yes |
| `imbl::Vector<T>` | O(1) | O(k log n) node copies | ~5 hops at 4M | automatic | yes |
| `CowVec<T>` | O(1) | n pointer memcpy, once | 1 hop | via compaction | no |
| `PagedVec<T>` | O(1) | root + touched pages | 2 hops | via compaction | no |
| `PieceVec<T>` | O(1) | n / `GROUP` pointer memcpy + k values | 1 hop | per allocation | no |

- If `T` is cheap to clone — numbers, small structs — use **`Arc<Vec<T>>`**
  and stop reading. Element clones are the cost this crate exists to avoid,
  and yours are free.
- If you want automatic reclamation and you edit heavily across many
  versions, **`imbl`** is excellent. The trade is tree-depth access.
- This crate's niche is **expensive-to-clone elements + snapshot-style
  work + flat, predictable access**. Divergence costs pointer copies.
  Access stays a fixed number of pointer hops. (A "hop" here is one
  dependent pointer dereference beyond the container's own header: what
  `Vec<T>` pays none of and `Vec<Arc<T>>` pays one of.)
- Within the crate: if you mutate in place, push, pop, insert or sort,
  pick **`CowVec`** or **`PagedVec`**. If the vector never changes length,
  every write is "a copy with these indexes replaced", and you want
  replaced values freed as old versions go away rather than kept until a
  compaction, pick **`PieceVec`**. Each of its copies still pays for
  the whole pointer list, so for many small edits to a very large vector
  `PagedVec` copies less.

## How it works

`CowVec` and `PagedVec` split *structure* from *storage*:

```text
CowVec                                PagedVec
------                                --------
items: Arc<Vec<*const T>>             pages: Arc<Vec<Arc<Page>>>
            |                                    |         Page = [*const T; 1024]
            v                                    v
       +---------------------- storage ----------------------+
       |  active bump arena  <-  frozen keep-alive chain     |
       +-----------------------------------------------------+
```

**Structure** is the pointer table. It is shared through `Arc` and copied
on first write (`Arc::make_mut`). `CowVec` copies the whole thing;
`PagedVec` copies the root table and whichever 8 KB pages you actually
touch.

**Storage** is bump arenas, append-only for as long as they are shared.
An instance only allocates into an arena it *uniquely owns*. The first allocation after a clone freezes the
now-shared arena onto an `Arc` keep-alive chain and starts a fresh one.
That is why `push`/`set` never take a lock: clones on different threads
never fight over the same arena. Values never move, so the raw pointers in
the structure stay valid as long as any descendant is still holding the
chain.

## PieceVec

`PieceVec<T, const GROUP: usize = 1>` is a piece table: immutable
buffers plus a list of pieces that view them, which is where the name
comes from. It is built from all of its values at once and never changes
afterwards. There is no `set`, `push` or
`make_mut`. The only way to "write" is `with_replaced`, which returns a
copy with some elements replaced and shares every untouched element with
the original:

```text
built:        [ a b c d e f g h ]                    one piece
replace d:    [ a b c ] [ D ] [ e f g h ]            views + one new value
replace g:    [ a b c ] [ D ] [ e f ] [ G ] [ h ]
```

Values are stored inline in shared `Arc<[T]>` slices, not in arenas. The
pieces left and right of a replaced element are *views* into the
allocation they already lived in, so no other value is copied, moved or
touched, and values that do not change stay contiguous in memory. Each
replaced element becomes a piece of its own.

```rust
use cow_vec::PieceVec;

let base: PieceVec<String> =
    ["a", "b", "c", "d"].into_iter().map(String::from).collect();
let next = base.with_replaced([(2, String::from("C"))]);

// The original is left as it was.
assert_eq!(base.to_vec(), ["a", "b", "c", "d"]);
assert_eq!(next.to_vec(), ["a", "b", "C", "d"]);

// Untouched elements are the very same values, not copies.
assert!(std::ptr::eq(&base[0], &next[0]));
assert!(std::ptr::eq(&base[3], &next[3]));

// [a b] [C] [d]
assert_eq!(base.piece_count(), 1);
assert_eq!(next.piece_count(), 3);
```

Updates may come in any order; an index that is out of bounds or appears
twice in one call panics. `clone()` is O(1). A copy that replaces elements
copies the pointer list (8 bytes per element, divided by `GROUP`),
rebuilds the piece list of the parts it touches, and allocates the
replaced values. Beyond that pointer copy, it does not depend on how many
elements are *not* replaced.

### Reading

Every vector carries one raw pointer per element (per group, see below),
so an indexed read is one load from that list and one dereference, with no
search and no data-dependent branch. `get` and `[i]` add only the bounds
check; `get_unchecked` has no branch at all. `iter` walks the pieces as
slices, and `pieces` hands them to you directly — the fastest way to read
everything, since elements that were never replaced come back as long
slices of one allocation:

```rust
use cow_vec::PieceVec;

let base: PieceVec<u32> = (0..8).collect();
let next = base.with_replaced([(3, 30), (6, 60)]);

assert_eq!(next.get(3), Some(&30));
assert_eq!(next.get(8), None);
// SAFETY: 5 < next.len().
assert_eq!(unsafe { *next.get_unchecked(5) }, 5);
assert_eq!(next.iter().sum::<u32>(), 0 + 1 + 2 + 30 + 4 + 5 + 60 + 7);

let slices: Vec<&[u32]> = next.pieces().collect();
assert_eq!(slices, [&[0, 1, 2][..], &[30], &[4, 5], &[60], &[7]]);
```

### Groups

`GROUP` trades the size of the pointer list against copying. With the
default of 1 there is a pointer per element and a replaced element becomes
a piece of its own. With `GROUP = n` there is one pointer per `n`
consecutive elements, so the list (and its copy on every write) is `n`
times smaller, but replacing an element clones the other elements of its
group into the new piece. Reads stay one load and one dereference.
Powers of two keep the index arithmetic to a shift and a mask.

### Rejoining pieces

Every copy cuts pieces, so a vector that is copied again and again
turns into many small ones. `with_replaced_and_rejoined` does what
`with_replaced` does and additionally joins neighbouring pieces back
into one new allocation, which restores contiguous memory at the price of
cloning those values. A `Rejoin` says when:

- Only *settled* pieces are joined: pieces whose values were not
  replaced for the last `min_age` copies. Elements that keep changing are
  left alone, because the next copy would cut them out again.
- `max_window` caps the elements in one joined piece, and `budget` caps
  the elements a single copy clones to join; work that does not fit is
  picked up by the next copy, from where this one stopped.
- `sparsity` decides what is worth it: a join must remove at least one
  piece for every `sparsity` elements it clones. A larger value joins
  more eagerly.

`Rejoin::default()` is `min_age: 64, max_window: 4096, budget: 4096,
sparsity: 32`. Age is counted per part, in copies that replaced an
element of that part, and joining only looks at the parts a copy replaces
elements in; a copy that replaces nothing joins nothing. Use it for the copies that live on; a copy that is about to be thrown
away gains nothing from the extra work.

```rust
use cow_vec::{PieceVec, Rejoin};

let rejoin = Rejoin { min_age: 4, ..Rejoin::default() };
let mut plain: PieceVec<u64> = (0..1_000).collect();
let mut rejoined = plain.clone();
for generation in 1..200u64 {
    let index = (generation as usize * 37) % 1_000;
    plain = plain.with_replaced([(index, generation)]);
    rejoined = rejoined.with_replaced_and_rejoined([(index, generation)], &rejoin);
}

assert_eq!(plain, rejoined); // same values, different layout
assert!(rejoined.piece_count() < plain.piece_count());
```

### Parts

Several vectors can sit behind one index space. `with_appended` places the
parts of another vector after this one's elements, and
`with_replaced_part` swaps one part for a newer version of the vector
that was appended there. Both share the pieces of their inputs: only
pointers are copied.

```rust
use cow_vec::PieceVec;

let left: PieceVec<u32> = vec![1, 2, 3].into();
let right: PieceVec<u32> = vec![4, 5].into();
let both = PieceVec::new().with_appended(&left).with_appended(&right);
assert_eq!(both.part_count(), 2);
assert_eq!(both.part_range(1), 3..5);

// A newer version of `left` takes its place.
let left2 = left.with_replaced([(0, 10)]);
let both2 = both.with_replaced_part(0, &left2);
assert_eq!(both2.to_vec(), [10, 2, 3, 4, 5]);
assert!(std::ptr::eq(&both2[3], &right[0]));
```

`with_replaced` works on the combined vector too, and each part keeps its
own clock for rejoining, so ages mean the same thing wherever a part is
placed. The replacement passed to `with_replaced_part` must be a single
part of the same length.

### Memory

Memory is released allocation by allocation, with no arena and nothing to
compact: an allocation is freed as soon as no piece of any live vector
points into it. A replaced value that had a piece of its own therefore
dies with the last vector that can see it, which is what keeps a sliding
window of live versions bounded. A replaced value that sits inside a
larger allocation, such as the one the vector was built in or one made
by a join, stays there until the neighbours that keep that allocation
alive are replaced or rejoined as well.

## Performance characteristics

| Operation | `CowVec` | `PagedVec` |
|---|---|---|
| `clone()` | O(1) | O(1) |
| first mutation after clone | O(n) pointer memcpy | O(PAGE_SIZE) per touched page |
| `get()` / `[i]` | O(1), 1 hop | O(1), 2 hops |
| `push()` | O(1) amortized, no lock | O(1) amortized, no lock |
| `set()` | O(1) + COW | O(1) + page COW |
| `pop()` / `truncate(k)` / `clear()` | O(1); O(k) prefix copy if shared | O(1), copies nothing |
| `insert(i)` / `remove(i)` | O(n - i) pointer memmove | O(n - i) pointer copies, rewrites pages after i |
| `sort_*()` | O(n log n) pointer swaps | O(n log n) pointer swaps, rewrites every page |
| `append()` | O(m) pointer copies | O(m) pointer copies; O(m / PAGE_SIZE) if page-aligned |
| bulk build (`from`/`collect`) | one allocation batch, values contiguous | same |

`PieceVec` has a different API, so it gets its own table. n is the
length, k the number of replaced elements:

| Operation | `PieceVec<T, GROUP>` |
|---|---|
| `clone()` | O(1) |
| `get()` / `[i]` | O(1), 1 hop, bounds check only |
| `get_unchecked()` | O(1), 1 hop, no branch |
| `iter()` / `pieces()` | walks the pieces as plain slices |
| `with_replaced(k)` | O(k log k) sort + O(n / `GROUP`) pointer memcpy + piece lists of the touched parts + k new values (with `GROUP > 1`, the rest of each touched group is cloned) |
| `with_replaced_and_rejoined(k)` | as `with_replaced`, plus at most `budget` element clones |
| `with_appended()` / `with_replaced_part()` | O(n / `GROUP`) pointer copies, no element touched |
| bulk build (`from`/`collect`) | one allocation, values contiguous |
| `push` / `set` / `insert` / `remove` / `sort` | not available: fixed length, immutable |

### Benchmarks

Median criterion times on an Apple M1 Pro. Elements are structs that own a
`String`, so cloning one actually allocates — the world these containers
are built for. "50 edits" replaces 50 scattered elements after a clone.
"chained" derives 32 such generations from each other and keeps every
version around.

| Scenario | `Vec` | `Arc<Vec>` | `Arc<Vec<Arc>>` | `imbl` | `CowVec` | `PagedVec` |
|---|---|---|---|---|---|---|
| clone, 100k | 2.5 ms | 9.5 ns | — | 19 ns | 12 ns | 12 ns |
| clone + 50 edits, 100k | 1.3 ms | 1.3 ms | 253 µs | 55 µs | 17 µs | **15 µs** |
| clone + 50 edits, 1M | 13.3 ms | 13.5 ms | 2.5 ms | 63 µs | 194 µs | **24 µs** |
| 32 chained generations, 1M | — | — | 81 ms | 2.5 ms | 8.2 ms | **1.1 ms** |
| 10k random reads, 1M | **7.8 µs** | — | 15.8 µs¹ | 330 µs | 16.9 µs | 17.2 µs |
| full iteration, 1M | **0.53 ms** | — | 1.00 ms¹ | 2.7 ms | 0.67 ms | 0.71 ms |
| build from `Vec`, 100k | — | — | — | 923 µs | **14 µs** | 55 µs |

¹ measured as `Vec<Arc<T>>` (the read path is identical).

`PieceVec` is not in the benchmark yet.

What the numbers actually mean:

- **Divergence is where this crate lives.** A 50-edit version of a
  1M-element vector: `PagedVec` 24 µs, `imbl` 63 µs, `CowVec` 194 µs, and
  the usual `Arc<Vec<Arc<T>>>` at 2.5 ms. `Arc<Vec<T>>` just pays the full
  13.5 ms element-clone bill — the one O(1)-clone types exist to spare you.
- **Access stays flat.** Random reads through `CowVec`/`PagedVec` cost
  about the same as through a plain `Vec<Arc<T>>` (one pointer chase) and
  ~20× less than walking `imbl`'s tree. Iteration lands within about a
  third of a plain `Vec`, and ahead of `Vec<Arc<T>>`.
- **Those read numbers are for a freshly built vector**, whose values sit
  in one chunk in index order. After every element has been replaced in
  scattered order (`cargo bench -- dirty`), random reads are unchanged
  (17 µs), but full iteration of 1M elements takes 2.2 ms for both types:
  still ahead of an equally scattered `Vec<Arc<T>>` at 3.0 ms, and
  `compact` brings it back to 0.67 ms.
- **Chained generations** are why `PagedVec` exists. That workload runs
  7× faster than `CowVec` (which recopies the whole pointer table every
  generation) and 2.2× faster than `imbl`.

Time is the weaker half of the chained-generation story. Keeping 32
versions of a 1M-element vector alive costs this much memory beyond the
base vector (`cargo run --release --example memory`):

| | `Arc<Vec<Arc>>` | `imbl` | `CowVec` | `PagedVec` |
|---|---|---|---|---|
| extra memory, 32 live versions | 244 MB | 7.5 MB | 244 MB | **12.6 MB** |
| per version | 7.6 MB | 0.24 MB | 7.6 MB | 0.39 MB |

Every `CowVec` version keeps its own 8 MB pointer table, exactly like
`Arc<Vec<Arc<T>>>`; a `PagedVec` version shares every page it did not
touch, so 50 edits cost about 50 pages plus a root table.

Reproduce with `cargo bench`. Hardware moves the numbers; the *ratios*
are the point.

## Memory model and compaction

This section is about `CowVec` and `PagedVec`. `PieceVec` has no
arenas and needs no compaction; see [its memory model](#memory).

Storage is append-only while anything else can see it. `set`, `pop`,
`remove`, and `clear` on a vector with live clones leave the old values
in place, because a clone might still be pointing at them, and the arenas
hand out pointers that cannot move.

Once a vector is the sole owner of its storage (never cloned, or every
clone and ancestor is gone) it behaves like `Vec` again: `pop` and
`remove` move values out, `set` and `truncate` drop the replaced values on
the spot, `make_mut` hands out the slot itself, and freed slots are reused
by later writes, so mutating in a loop does not grow the storage.

Garbage accumulates only for values a clone can still see. A version
history is the typical case, and two tools deal with it:

```rust
use cow_vec::CowVec;

let mut vec = CowVec::from(vec![1, 2, 3]);
let history: Vec<CowVec<i32>> = (0..100)
    .map(|i| {
        let snapshot = vec.clone();
        vec.set(0, i); // the snapshot still sees the old value
        snapshot
    })
    .collect();
assert_eq!(vec.storage_allocations(), 103); // 3 live + 100 kept for history

// Rebuild in place once you are past a threshold. With the history gone,
// nothing else shares the storage, so the elements are moved, not cloned:
drop(history);
vec.compact(50);
assert_eq!(vec.storage_allocations(), 3);

// Or build a compacted copy and keep the original as it is:
let copy = vec.clone_compacted(0);
assert_eq!(copy, vec);
```

Drop every clone of a lineage and all of its arenas go with it. A vector
that outlives its clones takes their arenas back on its next mutation.
Keep-alive chains drop iteratively, so a version chain hundreds of
thousands of generations deep unwinds without blowing the stack.

## Limitations

### `CowVec` and `PagedVec`

- **`&mut T` costs a clone while the storage is shared.** `make_mut`
  hands out the slot directly only when nothing else references the
  storage; otherwise it clones into a fresh slot first. There is no
  in-place mutation that other clones could see — that is the point.
- **`pop`/`remove`/`splice` need `T: Clone`** because, while the storage
  is shared, the original has to stay put for everyone else. They move
  the value out when it is not. `truncate` works for any `T`.
- **History is garbage until you compact**, as above. A sole owner
  reuses its slots, but every value a live clone can still see stays
  allocated, and so does its slot after that clone is gone, until the
  next `compact`.
- **Small cheap elements** do not belong here. The pointer hop and
  per-element allocation are pure overhead — use `Vec` or `Arc<Vec<T>>`.

### `PieceVec`

- **Fixed length, no mutable API.** There is no `push`, `pop`, `insert`,
  `remove`, `set` or `make_mut`; every write is a new vector from
  `with_replaced`. To change the length, build a new vector or append
  parts.
- **Every copy copies the pointer list.** That is 8 bytes per element
  (divided by `GROUP`) on each `with_replaced`, however few elements it
  replaces. For a handful of edits to a very large vector, `PagedVec`
  copies less.
- **The write API needs `T: Clone`.** `with_replaced` and
  `with_replaced_and_rejoined` require it even with `GROUP = 1`, because
  a larger `GROUP` and rejoining clone values. `with_appended` and
  `with_replaced_part` do not.
- **Stale values in shared allocations.** A replaced value that lives
  inside a larger allocation (the one the vector was built in, or a joined
  one) stays allocated while any of its neighbours is still in use, until
  they are replaced or rejoined too.
- **`GROUP > 1` constrains `with_appended`.** It panics unless the length
  of the vector being appended to is a multiple of `GROUP`, so the groups
  of the appended vector line up with the pointer list.
- It does not implement `CowVector`.

## Safety and testing

This crate is raw pointers into arenas that never move a value while
anything else can see it, so verification is part of the product:

- The **entire test suite runs under Miri** (Stacked Borrows) in CI —
  concurrency tests included. Pointer provenance is preserved through
  every allocation path.
- Both types share one **behavior suite** (the parity contract).
  `PagedVec` runs it at page sizes 1024 and 8, so page-boundary logic is
  hammered.
- Page-granularity tests check *which* pages diverge on a mutation, not
  just that the values come out right.
- `PieceVec` has its own suite: every read path is checked against a
  plain `Vec` model, at several `GROUP` sizes, with and without
  rejoining, plus a randomized model test that derives thousands of
  versions (replacements, rejoins, swapped parts, short-lived forks) with
  a sliding window of live ones. It runs under Miri with the rest, the
  model test with fewer steps.

## Migration from 1.x

| 1.x | 2.0 |
|---|---|
| `vec[i] = x` (via `IndexMut`) | `vec.set(i, x)` |
| `vec[i] += 1` | `*vec.make_mut(i) += 1` |
| `vec.pop()` → `Option<&T>` | `vec.pop()` → `Option<T>` (`T: Clone`) |
| `vec.remove(i)` → `&T` | `vec.remove(i)` → `T` (`T: Clone`) |
| `vec.splice(..)` → `Vec<&T>` | `vec.splice(..)` → `Vec<T>` |
| `vec.position(p)` | `vec.iter().position(p)` |
| `vec.clone_with_max_capacity(n)` | `vec.clone_compacted(n)` |

1.x also had a soundness bug in `IndexMut`: a write through a pointer that
had lost write provenance — undefined behavior, found by Miri. 2.0 fixes
the provenance handling everywhere and takes the footgun API out.

## License

MIT
