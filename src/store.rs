//! The thread-safe interned graph store (plan M1).
//!
//! # Locking discipline
//!
//! Interning is a read-modify-write on shared state: look up the structural key in the intern
//! table and, only if absent, push a new node and record its id. To keep that atomic and
//! race-free, the entire inner state (arena + intern table + outputs) sits behind a single
//! [`std::sync::Mutex`]. A `RwLock` would not help — interning writes on the common path — and
//! sharding is deferred because a node's `inputs` reference ids in the shared arena, so a sharded
//! design would need cross-shard coordination to validate them. The single mutex is therefore the
//! documented discipline; it is correct under the GIL and under free-threaded 3.14t. The critical
//! section is short (a hash lookup + two pushes), so contention is acceptable for the MVP; finer
//! sharding is a tracked improvement. A `loom` model of this critical section lives in the
//! `loom_model` test module below (run with `RUSTFLAGS="--cfg loom" cargo test --lib loom_model`).

#[cfg(not(loom))]
use std::sync::{Mutex, MutexGuard};

#[cfg(loom)]
use loom::sync::{Mutex, MutexGuard};

use std::hash::{BuildHasher, RandomState};

use hashbrown::hash_table::{Entry, HashTable};

use crate::node::{index, NodeId, NodeKey, PayloadDescriptor};
use crate::optimizer::{self, NodeMap, ReductionReport, RewriteEngine};
use crate::param::ParamMap;

/// Error returned when a referenced node id is not in the arena.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BadNodeId(pub NodeId);

impl std::fmt::Display for BadNodeId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "no node with id {}", self.0)
    }
}

struct Inner {
    nodes: Vec<NodeKey>,
    /// ids into `nodes`, hashed by `hasher` over the key they index
    intern: HashTable<NodeId>,
    hasher: RandomState,
    outputs: Vec<NodeId>,
    /// §8.2(i), populated only by [`GraphStore::from_reduced`]: where each node of the arena this
    /// store was REDUCED FROM landed here. Empty for every hand-built or deserialized store —
    /// those have no arena behind them.
    node_map: NodeMap,
}

pub(crate) struct GraphStore {
    inner: Mutex<Inner>,
}

impl Default for GraphStore {
    fn default() -> Self {
        Self::new()
    }
}

impl GraphStore {
    pub(crate) fn new() -> Self {
        Self {
            inner: Mutex::new(Inner {
                nodes: Vec::new(),
                intern: HashTable::new(),
                hasher: RandomState::new(),
                outputs: Vec::new(),
                node_map: Vec::new(),
            }),
        }
    }

    #[allow(
        clippy::expect_used,
        reason = "poisoning needs a panic mid-update, and the critical sections do not panic"
    )]
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner
            .lock()
            .expect("graphed-core store mutex poisoned")
    }

    /// Intern a key, validating any input ids in the same critical section.
    #[allow(
        clippy::indexing_slicing,
        reason = "the table holds only ids already pushed to the arena"
    )]
    fn intern(&self, key: NodeKey) -> Result<NodeId, BadNodeId> {
        let mut g = self.lock();
        let Inner {
            nodes,
            intern,
            hasher,
            ..
        } = &mut *g;
        let len = nodes.len() as NodeId;
        for &i in key.inputs() {
            if i >= len {
                return Err(BadNodeId(i));
            }
        }
        let arena = &*nodes;
        let hash = hasher.hash_one(&key);
        match intern.entry(
            hash,
            |&id| arena[index(id)] == key,
            |&id| hasher.hash_one(&arena[index(id)]),
        ) {
            Entry::Occupied(hit) => Ok(*hit.get()),
            Entry::Vacant(slot) => {
                slot.insert(len);
                nodes.push(key);
                Ok(len)
            }
        }
    }

    /// The locked arena, refusing an output id it does not hold (the DCE pass indexes it unchecked).
    fn holding(&self, outputs: &[NodeId]) -> Result<MutexGuard<'_, Inner>, BadNodeId> {
        let g = self.lock();
        match outputs.iter().find(|&&o| o >= g.nodes.len() as NodeId) {
            Some(&bad) => Err(BadNodeId(bad)),
            None => Ok(g),
        }
    }

    #[allow(
        clippy::expect_used,
        reason = "a source has no inputs, so interning it cannot fail"
    )]
    pub(crate) fn add_source(&self, name: String, params: ParamMap) -> NodeId {
        self.intern(NodeKey::Source { name, params })
            .expect("source has no inputs")
    }

    pub(crate) fn add_op(
        &self,
        name: String,
        inputs: Vec<NodeId>,
        params: ParamMap,
    ) -> Result<NodeId, BadNodeId> {
        self.intern(NodeKey::Op {
            name,
            params,
            inputs,
        })
    }

    pub(crate) fn add_reduction(
        &self,
        name: String,
        inputs: Vec<NodeId>,
        params: ParamMap,
    ) -> Result<NodeId, BadNodeId> {
        self.intern(NodeKey::Reduction {
            name,
            params,
            inputs,
        })
    }

    pub(crate) fn add_external(
        &self,
        descriptor: PayloadDescriptor,
        inputs: Vec<NodeId>,
        params: ParamMap,
    ) -> Result<NodeId, BadNodeId> {
        self.intern(NodeKey::External {
            descriptor: Box::new(descriptor),
            params,
            inputs,
        })
    }

    /// Record an `Exchange` boundary (plan M39): its `scheme` `ParamMap` is its identity, its one
    /// logical `input` is the partition it repartitions.
    pub(crate) fn add_exchange(
        &self,
        inputs: Vec<NodeId>,
        scheme: ParamMap,
    ) -> Result<NodeId, BadNodeId> {
        self.intern(NodeKey::Exchange { scheme, inputs })
    }

    /// Record a `Join` boundary (plan M40 §2.1): two co-partitioned inputs `[left, right]` combined
    /// per `scheme` (`how`, `on`). Like `Exchange`, its identity is its `scheme` + its ordered inputs.
    pub(crate) fn add_join(
        &self,
        inputs: Vec<NodeId>,
        scheme: ParamMap,
    ) -> Result<NodeId, BadNodeId> {
        self.intern(NodeKey::Join { scheme, inputs })
    }

    pub(crate) fn mark_output(&self, id: NodeId) -> Result<(), BadNodeId> {
        let mut g = self.lock();
        if id >= g.nodes.len() as NodeId {
            return Err(BadNodeId(id));
        }
        if !g.outputs.contains(&id) {
            g.outputs.push(id);
        }
        Ok(())
    }

    pub(crate) fn node_count(&self) -> usize {
        self.lock().nodes.len()
    }

    /// §8.2(i)'s record→reduced correspondence, indexed by the id of the arena this store was
    /// reduced from. Empty unless this store came out of a reduction.
    pub(crate) fn node_map(&self) -> NodeMap {
        self.lock().node_map.clone()
    }

    /// Intern a pre-built `NodeKey` (used when rebuilding the reduced graph).
    pub(crate) fn add_key(&self, key: NodeKey) -> Result<NodeId, BadNodeId> {
        self.intern(key)
    }

    /// One node's key, cloned under the lock (decoding it allocates Python objects, outside it).
    pub(crate) fn node(&self, id: NodeId) -> Result<NodeKey, BadNodeId> {
        let at = usize::try_from(id).map_err(|_| BadNodeId(id))?;
        self.lock().nodes.get(at).cloned().ok_or(BadNodeId(id))
    }

    /// Snapshot the arena + outputs for the optimizer (clone under one lock).
    pub(crate) fn snapshot(&self) -> (Vec<NodeKey>, Vec<NodeId>) {
        let g = self.lock();
        (g.nodes.clone(), g.outputs.clone())
    }

    /// Snapshot only the nodes with id >= `start` (the delta an `IncrementalReducer` consumes).
    pub(crate) fn snapshot_from(&self, start: usize) -> Vec<NodeKey> {
        let g = self.lock();
        g.nodes.get(start..).unwrap_or_default().to_vec()
    }

    /// The marked output ids, in mark order.
    pub(crate) fn outputs(&self) -> Vec<NodeId> {
        self.lock().outputs.clone()
    }

    /// Rebuild a `Reduced` form into a fresh interned store.
    #[allow(
        clippy::expect_used,
        clippy::indexing_slicing,
        reason = "a Reduced graph is topological, so map holds every id it names"
    )]
    pub(crate) fn from_reduced(red: optimizer::Reduced) -> (Self, ReductionReport) {
        let store = Self::new();
        let mut map: Vec<NodeId> = Vec::with_capacity(red.nodes.len());
        for key in &red.nodes {
            let remapped: Vec<NodeId> = key.inputs().iter().map(|&i| map[index(i)]).collect();
            let id = store
                .add_key(key.with_inputs(remapped))
                .expect("reduced graph references only earlier nodes");
            map.push(id);
        }
        for &o in &red.outputs {
            store
                .mark_output(map[index(o)])
                .expect("reduced output is valid");
        }
        // the correspondence rides `map` — the same re-intern remap the inputs and outputs above
        // ride, not a separate defensive leg. CSE has already deduplicated, so no known input
        // makes this remap anything but the identity; composing keeps it correct if one does.
        store.lock().node_map = red
            .node_map
            .iter()
            .map(|landed| landed.map(|(r, member)| (map[index(r)], member)))
            .collect();
        (store, red.report)
    }

    /// Reduce the graph via the M4 pipeline (DCE + CSE + equality-saturation stage fusion) into a
    /// fresh interned store. Returns the reduced store and the reduction report.
    pub(crate) fn reduce(&self, engine: &dyn RewriteEngine) -> (Self, ReductionReport) {
        self.reduce_with(engine, optimizer::FusionMode::SingleUse)
    }

    /// `reduce` with an explicit stage-fusion mode (see `optimizer::FusionMode`).
    pub(crate) fn reduce_with(
        &self,
        engine: &dyn RewriteEngine,
        mode: optimizer::FusionMode,
    ) -> (Self, ReductionReport) {
        // the lock spans only DCE, the one pass that reads the arena, never the engine run
        let (reachable, input_nodes) = {
            let g = self.lock();
            (optimizer::reachable(&g.nodes, &g.outputs), g.nodes.len())
        };
        Self::from_reduced(optimizer::reduce_reachable(
            reachable,
            input_nodes,
            engine,
            mode,
        ))
    }

    /// `reduce_with` against an EXPLICIT output set — the compile request's — ignoring stored
    /// marks entirely (M22: outputs are a property of the compile request, not store state, so
    /// compiling is a READ-ONLY operation and sequential compiles never cross-talk).
    pub(crate) fn reduce_with_outputs(
        &self,
        outputs: &[NodeId],
        engine: &dyn RewriteEngine,
        mode: optimizer::FusionMode,
    ) -> Result<(Self, ReductionReport), BadNodeId> {
        let (reachable, input_nodes) = {
            let g = self.holding(outputs)?;
            (optimizer::reachable(&g.nodes, outputs), g.nodes.len())
        };
        Ok(Self::from_reduced(optimizer::reduce_reachable(
            reachable,
            input_nodes,
            engine,
            mode,
        )))
    }

    /// `opt_level=0` (M6): the 1:1 cone of `outputs` — M4's DCE without the rewrites — rebuilt into
    /// a fresh store marked with `outputs`, whose `node_map` sends each kept id to
    /// `(cone id, None)`.
    pub(crate) fn cone(&self, outputs: &[NodeId]) -> Result<Self, BadNodeId> {
        let (kept, outs, remap) =
            optimizer::dead_code_elimination(&self.holding(outputs)?.nodes, outputs, None);
        let reduced = optimizer::Reduced {
            nodes: kept,
            outputs: outs.into_iter().map(|o| o as NodeId).collect(),
            report: ReductionReport::default(),
            node_map: remap
                .into_iter()
                .map(|r| (r != optimizer::DROPPED).then_some((r as NodeId, None)))
                .collect(),
        };
        Ok(Self::from_reduced(reduced).0)
    }

    /// One-shot incremental reduction of the current graph — same result as `reduce`. For genuine
    /// step-by-step reduction while building, use `optimizer::IncrementalReducer`, which processes
    /// only the delta per step (and whose work counter proves it).
    pub(crate) fn reduce_incremental(&self, engine: &dyn RewriteEngine) -> (Self, ReductionReport) {
        self.reduce(engine)
    }

    /// Byte-stable graphviz rendering: nodes in id order, edges in (node, input-position) order.
    pub(crate) fn to_dot(&self) -> String {
        use std::fmt::Write as _;
        let g = self.lock();
        let mut out = String::from("digraph graphed {\n");
        for (id, node) in g.nodes.iter().enumerate() {
            let shape = if g.outputs.contains(&(id as NodeId)) {
                ", shape=doublecircle"
            } else {
                ""
            };
            // writing to a String is infallible
            let _ = writeln!(out, "  n{id} [label=\"{}\"{shape}];", escape(&node.label()));
        }
        for (id, node) in g.nodes.iter().enumerate() {
            for &src in node.inputs() {
                let _ = writeln!(out, "  n{src} -> n{id};");
            }
        }
        out.push_str("}\n");
        out
    }
}

fn escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

#[cfg(test)]
#[cfg(not(loom))]
#[allow(
    clippy::many_single_char_names,
    reason = "test graphs name their nodes a, b, c as the plan's examples do"
)]
mod tests {
    use super::*;
    use crate::optimizer::{EggEngine, EngineGraph, FusionMode};
    use crate::param::ParamValue::Int;
    use std::sync::{mpsc, Arc};
    use std::time::Duration;

    /// Counts this thread's live heap bytes and their high-water mark, so a test can bound what
    /// one call holds.
    mod heap {
        use std::alloc::{GlobalAlloc, Layout, System};
        use std::cell::Cell;

        thread_local! {
            static LIVE: Cell<isize> = const { Cell::new(0) };
            static PEAK: Cell<isize> = const { Cell::new(0) };
        }

        struct Counting;

        #[global_allocator]
        static ALLOC: Counting = Counting;

        fn track(size: usize, sign: isize) {
            let delta = sign * isize::try_from(size).unwrap_or(isize::MAX);
            // `try_with`: an allocation during thread teardown finds the counters already gone
            let _ = LIVE.try_with(|live| {
                live.set(live.get() + delta);
                let _ = PEAK.try_with(|peak| peak.set(peak.get().max(live.get())));
            });
        }

        // SAFETY: each method forwards its arguments unchanged to `System`, whose contract is the
        // caller's, and only counts bytes besides.
        unsafe impl GlobalAlloc for Counting {
            unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
                // SAFETY: the caller upholds `GlobalAlloc::alloc`'s contract, which `System` shares.
                let p = unsafe { System.alloc(layout) };
                if !p.is_null() {
                    track(layout.size(), 1);
                }
                p
            }

            unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
                // SAFETY: `p` came from `alloc` above, so from `System`, with this `layout`.
                unsafe { System.dealloc(p, layout) };
                track(layout.size(), -1);
            }
        }

        /// The most bytes `f` held at once beyond what was live when it started.
        pub(super) fn peak_during<R>(f: impl FnOnce() -> R) -> usize {
            let base = LIVE.with(Cell::get);
            PEAK.with(|p| p.set(base));
            drop(f());
            usize::try_from(PEAK.with(Cell::get) - base).unwrap_or(0)
        }
    }

    #[test]
    fn reducing_a_small_cone_does_not_copy_the_arena() {
        let dead = 20_000;
        let s = GraphStore::new();
        for i in 0..dead {
            s.add_source(format!("dead{i}"), pm(vec![("i", Int(i))]));
        }
        let src = s.add_source("events".into(), pm(vec![]));
        let out = s.add_op("pt".into(), vec![src], pm(vec![])).unwrap();
        s.mark_output(out).unwrap();
        // a copy of the arena is at least `dead` keys; the per-input-node maps are a fraction of one
        let bound = usize::try_from(dead).unwrap() * std::mem::size_of::<NodeKey>();
        let engine = EggEngine::default();
        let peaks = [
            heap::peak_during(|| s.reduce_with(&engine, FusionMode::SingleUse)),
            heap::peak_during(|| s.reduce_with_outputs(&[out], &engine, FusionMode::SingleUse)),
            heap::peak_during(|| s.cone(&[out])),
        ];
        assert!(peaks.iter().all(|&p| p < bound), "{peaks:?} vs {bound}");
    }

    /// Asks another thread for the store's node count while the engine runs.
    struct LockProbe(Arc<GraphStore>);

    impl RewriteEngine for LockProbe {
        fn canonicalize(&self, graph: &EngineGraph) -> (EngineGraph, Vec<usize>) {
            let (tx, rx) = mpsc::channel();
            let store = Arc::clone(&self.0);
            std::thread::spawn(move || tx.send(store.node_count()));
            assert!(
                rx.recv_timeout(Duration::from_secs(10)).is_ok(),
                "the store stayed locked across the engine run"
            );
            EggEngine::default().canonicalize(graph)
        }
    }

    #[test]
    fn the_engine_runs_without_the_store_lock() {
        let s = Arc::new(GraphStore::new());
        let src = s.add_source("events".into(), pm(vec![]));
        let out = s.add_op("pt".into(), vec![src], pm(vec![])).unwrap();
        s.mark_output(out).unwrap();
        let probe = LockProbe(Arc::clone(&s));
        s.reduce_with(&probe, FusionMode::SingleUse);
        s.reduce_with_outputs(&[out], &probe, FusionMode::SingleUse)
            .unwrap();
    }

    #[test]
    fn each_key_is_stored_once_in_a_slot_without_the_descriptor() {
        let n = 1000;
        let s = GraphStore::new();
        for i in 0..n {
            s.add_source(format!("s{i}"), pm(vec![]));
        }
        // the intern table holds an id per node, not a second copy of its key
        let table = s.lock().intern.allocation_size();
        assert!(table <= n * 32, "{table} bytes for {n} ids");
        // the payload descriptor, the largest field, sits behind a pointer
        assert!(std::mem::size_of::<NodeKey>() <= 96);
    }

    fn pm(entries: Vec<(&str, crate::param::ParamValue)>) -> ParamMap {
        ParamMap::new(
            entries
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
        )
    }

    #[test]
    fn identical_structure_interns() {
        let s = GraphStore::new();
        let src = s.add_source("e".into(), pm(vec![]));
        let a = s.add_op("pt".into(), vec![src], pm(vec![])).unwrap();
        let b = s.add_op("pt".into(), vec![src], pm(vec![])).unwrap();
        assert_eq!(a, b);
        assert_eq!(s.node_count(), 2);
    }

    #[test]
    fn nan_canonicalizes_zero_signed_distinct() {
        use crate::param::ParamValue::Float;
        let s = GraphStore::new();
        let src = s.add_source("e".into(), pm(vec![]));
        let nan1 = s
            .add_op("k".into(), vec![src], pm(vec![("v", Float(f64::NAN))]))
            .unwrap();
        let nan2 = s
            .add_op("k".into(), vec![src], pm(vec![("v", Float(-f64::NAN))]))
            .unwrap();
        let pos = s
            .add_op("k".into(), vec![src], pm(vec![("v", Float(0.0))]))
            .unwrap();
        let neg = s
            .add_op("k".into(), vec![src], pm(vec![("v", Float(-0.0))]))
            .unwrap();
        assert_eq!(nan1, nan2, "all NaNs intern to one node");
        assert_ne!(pos, neg, "0.0 and -0.0 are distinct");
        assert_ne!(nan1, pos);
    }

    #[test]
    fn output_scoped_reduce_ignores_marks_and_matches_single_mark_store() {
        use crate::optimizer::EggEngine;
        let build = || {
            let s = GraphStore::new();
            let src = s.add_source("events".into(), pm(vec![]));
            let a = s.add_op("pt".into(), vec![src], pm(vec![])).unwrap();
            let b = s.add_op("eta".into(), vec![src], pm(vec![])).unwrap();
            (s, a, b)
        };
        let (s, a, b) = build();
        s.mark_output(a).unwrap(); // stale state from an earlier compile
        let (scoped, _) = s
            .reduce_with_outputs(
                &[b],
                &EggEngine::default(),
                optimizer::FusionMode::SingleUse,
            )
            .unwrap();
        let (reference, ()) = {
            let (s2, _a2, b2) = build();
            s2.mark_output(b2).unwrap();
            (s2.reduce(&EggEngine::default()).0, ())
        };
        assert_eq!(
            crate::serialize::serialize(&scoped).unwrap(),
            crate::serialize::serialize(&reference).unwrap(),
            "explicit-outputs reduce is byte-identical to a fresh single-mark store"
        );
        assert_eq!(s.outputs(), vec![a], "compiling wrote no store state");
        // invalid ids are rejected, not silently dropped
        assert!(s
            .reduce_with_outputs(
                &[10_000],
                &EggEngine::default(),
                optimizer::FusionMode::SingleUse
            )
            .is_err());
    }

    #[test]
    fn reducing_a_reduced_store_keeps_distinct_same_size_stages() {
        use crate::optimizer::EggEngine;
        let s = GraphStore::new();
        let src = s.add_source("e".into(), pm(vec![]));
        let a = s.add_op("neg".into(), vec![src], pm(vec![])).unwrap();
        let b = s.add_op("abs".into(), vec![src], pm(vec![])).unwrap();
        s.mark_output(a).unwrap();
        s.mark_output(b).unwrap();
        let (once, _) = s.reduce(&EggEngine::default());
        let (twice, _) = once.reduce(&EggEngine::default());
        assert_eq!((once.node_count(), once.outputs()), (3, vec![1, 2]));
        assert_eq!(
            crate::serialize::serialize(&twice).unwrap(),
            crate::serialize::serialize(&once).unwrap(),
            "a reduced store is a fixed point of reduce"
        );
    }

    #[test]
    fn serialize_with_scopes_the_output_flags() {
        let s = GraphStore::new();
        let src = s.add_source("events".into(), pm(vec![]));
        let a = s.add_op("pt".into(), vec![src], pm(vec![])).unwrap();
        let b = s.add_op("eta".into(), vec![src], pm(vec![])).unwrap();
        s.mark_output(a).unwrap();
        let scoped =
            crate::serialize::deserialize(&crate::serialize::serialize_with(&s, &[b]).unwrap())
                .expect("round trip");
        assert_eq!(scoped.outputs(), vec![b], "exactly the requested set");
        let legacy = crate::serialize::deserialize(&crate::serialize::serialize(&s).unwrap())
            .expect("round trip");
        assert_eq!(
            legacy.outputs(),
            vec![a],
            "the default stays the marks path"
        );
    }

    #[test]
    fn cone_keeps_what_the_outputs_reach_one_to_one() {
        let build = || {
            let s = GraphStore::new();
            let src = s.add_source("events".into(), pm(vec![]));
            let pt = s.add_op("pt".into(), vec![src], pm(vec![])).unwrap();
            let neg = s.add_op("neg".into(), vec![pt], pm(vec![])).unwrap();
            (s, pt, neg)
        };
        let s = GraphStore::new();
        let src = s.add_source("events".into(), pm(vec![]));
        s.add_op("eta".into(), vec![src], pm(vec![])).unwrap();
        let pt = s.add_op("pt".into(), vec![src], pm(vec![])).unwrap();
        let neg = s.add_op("neg".into(), vec![pt], pm(vec![])).unwrap();
        let cone = s.cone(&[neg, pt]).unwrap();
        let (reference, rpt, rneg) = build();
        reference.mark_output(rneg).unwrap();
        reference.mark_output(rpt).unwrap();
        assert_eq!(
            crate::serialize::serialize(&cone).unwrap(),
            crate::serialize::serialize(&reference).unwrap()
        );
        assert_eq!(
            cone.node_map(),
            vec![Some((0, None)), None, Some((1, None)), Some((2, None))]
        );
        assert!(s.outputs().is_empty(), "the cone wrote no store state");
        assert_eq!(s.cone(&[pt, 99]).err(), Some(BadNodeId(99)));
    }

    #[test]
    fn bad_input_rejected() {
        let s = GraphStore::new();
        assert_eq!(
            s.add_op("x".into(), vec![99], pm(vec![])),
            Err(BadNodeId(99))
        );
        assert_eq!(s.mark_output(99), Err(BadNodeId(99)));
    }

    #[test]
    fn external_descriptor_participates_in_identity() {
        let s = GraphStore::new();
        let src = s.add_source("e".into(), pm(vec![]));
        let d = |hash: &str| PayloadDescriptor {
            kind: "onnx".into(),
            content_hash: hash.into(),
            framework: "ort".into(),
            version: "1".into(),
            io_schema: "x".into(),
            preprocessing_ref: None,
        };
        let a = s.add_external(d("h1"), vec![src], pm(vec![])).unwrap();
        let b = s.add_external(d("h1"), vec![src], pm(vec![])).unwrap();
        let c = s.add_external(d("h2"), vec![src], pm(vec![])).unwrap();
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn concurrent_interning_counts_exactly() {
        use std::sync::Arc;
        use std::thread;
        let s = Arc::new(GraphStore::new());
        let src = s.add_source("e".into(), pm(vec![]));
        let mut handles = vec![];
        for _ in 0..16 {
            let s = Arc::clone(&s);
            handles.push(thread::spawn(move || {
                for i in 0..100 {
                    // every thread builds the SAME 100 ops -> heavy intern contention
                    s.add_op(
                        "op".into(),
                        vec![src],
                        pm(vec![("i", crate::param::ParamValue::Int(i))]),
                    )
                    .unwrap();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(s.node_count(), 1 + 100);
    }

    #[test]
    fn to_dot_is_byte_stable() {
        let build = || {
            let s = GraphStore::new();
            let src = s.add_source(
                "e".into(),
                pm(vec![("uri", crate::param::ParamValue::Str("f".into()))]),
            );
            let pt = s.add_op("pt".into(), vec![src], pm(vec![])).unwrap();
            s.mark_output(pt).unwrap();
            s.to_dot()
        };
        assert_eq!(build(), build());
        assert!(build().starts_with("digraph"));
    }
}

/// loom model of the intern critical section (plan M1: "a `loom` test of the locking discipline").
///
/// Run with: `RUSTFLAGS="--cfg loom" cargo test --lib loom_model`. loom exhaustively explores the
/// thread interleavings around the store's `Mutex` (which is `loom::sync::Mutex` under `--cfg loom`)
/// and asserts that two threads interning the same structural key produce exactly one node and the
/// same id — i.e. the single-mutex discipline is free of races and lost updates.
#[cfg(all(test, loom))]
mod loom_model {
    use super::*;
    use crate::param::ParamMap;
    use loom::sync::Arc;

    #[test]
    fn concurrent_intern_of_same_key_creates_one_node() {
        loom::model(|| {
            let s = Arc::new(GraphStore::new());
            let src = s.add_source("e".into(), ParamMap::new(vec![]));
            let handle = {
                let s = Arc::clone(&s);
                loom::thread::spawn(move || {
                    s.add_op("pt".into(), vec![src], ParamMap::new(vec![]))
                        .unwrap()
                })
            };
            let id_main = s
                .add_op("pt".into(), vec![src], ParamMap::new(vec![]))
                .unwrap();
            let id_other = handle.join().unwrap();
            assert_eq!(id_main, id_other);
            assert_eq!(s.node_count(), 2); // source + exactly one interned op
        });
    }
}
