//! The M4 reduction pipeline: DCE + CSE (outside the engine) and stage fusion, around the
//! equality-saturation `RewriteEngine` (egg).
//!
//! ```text
//! reduce(graph):
//!   reachable = dead_code_elimination(graph, outputs)   # plain reachability pass
//!   canonical = engine.canonicalize(reachable)          # genuine equality saturation (egg)
//!   deduped   = cse(canonical)                           # hash-consing (M1 property, re-asserted)
//!   stages    = stage_fusion(deduped)                    # maximal op-runs between boundaries
//!   rebuild stages into a fresh interned GraphStore      # interning gives CSE again
//! ```

mod engine;
mod incremental;

use std::collections::HashMap;

pub(crate) use engine::{EggEngine, EngineGraph, EngineNode, RewriteEngine};
use engine::{IDENTITY_TOKENS, SYMMETRIC_OPS};
pub(crate) use incremental::IncrementalReducer;

use crate::node::{index, NodeId, NodeKey, StageOp, StageRef};

/// How aggressively ops fuse into stages. `SingleUse` is the original M4 behavior (an op fuses only
/// into its sole consumer) and stays the default — it is pinned by the frozen M4 suite. `Maximal`
/// additionally fuses a fan-out op when ALL of its consumers are ops that land in one stage, so a
/// diamond inside an op region becomes ONE stage (the glossary's "maximal fused run"). Both modes
/// never cross a boundary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum FusionMode {
    #[default]
    SingleUse,
    Maximal,
}

/// Stats reported for one reduction (plan M4 `reduction_report`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ReductionReport {
    pub input_nodes: usize,
    pub reachable_nodes: usize,
    pub canonical_nodes: usize,
    pub stages: usize,
    pub reduced_nodes: usize,
    pub boundary_nodes: usize,
}

/// Where one input node landed in the reduced graph: the reduced node id, plus its position in
/// that node's member list when the node fused into a Stage (`None` for a boundary, which reduces
/// to itself).
pub(crate) type Landing = (NodeId, Option<usize>);

/// §8.2(i)'s record→reduced correspondence, indexed by input-arena node id. `None` where DCE
/// dropped the node.
pub(crate) type NodeMap = Vec<Option<Landing>>;

/// The reduced graph: interned `NodeKey`s (topological), remapped outputs, and the report.
pub(crate) struct Reduced {
    pub nodes: Vec<NodeKey>,
    pub outputs: Vec<NodeId>,
    pub report: ReductionReport,
    /// §8.2(i): the four passes' re-indexings composed into one map keyed by INPUT-arena node id.
    pub node_map: NodeMap,
}

/// Run the full reduction with an explicit fusion mode (see [`FusionMode`]). `nodes` is the
/// interned arena (topological by id); `outputs` are marked output ids. Returns reduced `NodeKey`s
/// whose inputs reference indices *within the returned list*.
#[cfg(test)]
pub(crate) fn reduce_with_mode(
    nodes: &[NodeKey],
    outputs: &[NodeId],
    engine: &dyn RewriteEngine,
    mode: FusionMode,
) -> Reduced {
    reduce_reachable(reachable(nodes, outputs), nodes.len(), engine, mode)
}

/// Pass 1, DCE: the nodes reachable from `outputs`, symmetric operands in canonical order.
pub(crate) fn reachable(
    nodes: &[NodeKey],
    outputs: &[NodeId],
) -> (Vec<NodeKey>, Vec<usize>, Vec<usize>) {
    dead_code_elimination(nodes, outputs, Some(&symmetric_swaps(nodes)))
}

/// The full reduction over an arena whose symmetric ops `swap` orients; `None` for an arena that
/// is already oriented (the incremental reducer's canonical arena).
pub(crate) fn reduce_oriented(
    nodes: &[NodeKey],
    outputs: &[NodeId],
    swap: Option<&[bool]>,
    engine: &dyn RewriteEngine,
    mode: FusionMode,
) -> Reduced {
    reduce_reachable(
        dead_code_elimination(nodes, outputs, swap),
        nodes.len(),
        engine,
        mode,
    )
}

/// Passes 2–4 over pass 1's output (`dead_code_elimination` of an arena of `input_nodes` nodes),
/// the only pass that reads the arena, so a store can run it under its lock and the rest without.
#[allow(
    clippy::indexing_slicing,
    reason = "each pass's remap is total over the graph the previous pass produced"
)]
pub(crate) fn reduce_reachable(
    (reachable_keys, reachable_outputs, dce_map): (Vec<NodeKey>, Vec<usize>, Vec<usize>),
    input_nodes: usize,
    engine: &dyn RewriteEngine,
    mode: FusionMode,
) -> Reduced {
    // operator-token -> a NodeKey template, for reconstructing boundary nodes after canonicalization
    let mut templates: HashMap<String, NodeKey> = HashMap::new();
    for key in &reachable_keys {
        templates.entry(key.token()).or_insert_with(|| key.clone());
    }
    let reachable_nodes = reachable_keys.len();

    // 2. canonicalize via the engine (equality saturation behind RewriteEngine). Each pass's input
    // is dropped once the next pass has its output, so no two passes' graphs are alive beside it.
    let eg = to_engine_graph(&reachable_keys, &reachable_outputs);
    drop(reachable_keys);
    let (canonical, canon_map) = engine.canonicalize(&eg);
    drop(eg);

    // 3. CSE — hash-cons identical (token, inputs) nodes (a plain pass, not the engine).
    let (deduped, cse_map) = cse(&canonical);
    drop(canonical);

    // 4. stage fusion + rebuild.
    let (mut out, landing) = stage_fusion(&deduped, &templates, mode);
    out.report.input_nodes = input_nodes;
    out.report.reachable_nodes = reachable_nodes;
    out.report.canonical_nodes = deduped.nodes.len();
    drop(deduped);
    // §8.2(i): compose the four re-indexings each pass already computed. Read-only data the
    // reducer produced anyway — no pass changes what it emits (§3.1).
    out.node_map = dce_map
        .iter()
        .map(|&d| (d != DROPPED).then(|| landing[cse_map[canon_map[d]]]))
        .collect();
    out
}

/// The engine's commute rule applies to this node (`(op|<sym> ?a ?b)`: no params, two inputs).
pub(crate) fn is_symmetric(key: &NodeKey) -> bool {
    matches!(key, NodeKey::Op { name, params, inputs }
        if inputs.len() == 2 && params.is_empty() && SYMMETRIC_OPS.contains(&name.as_str()))
}

/// A node's structural key from its inputs' keys: FNV-1a 128 over the injective token and the
/// input keys, so it is stable across Rust releases and platforms. It is invariant under the
/// engine's rules: an identity op (`x+0`, `x*1`) has its input's key and a symmetric op hashes its
/// operand keys sorted, so commuted twins share a key whichever was recorded first.
/// `token` is `key.token()`, passed in so a caller that already built it does not build it again.
pub(crate) fn structural_key(key: &NodeKey, token: &str, input_keys: &[u128]) -> u128 {
    const OFFSET: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
    const PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;
    if let [only] = input_keys {
        if matches!(key, NodeKey::Op { .. }) && IDENTITY_TOKENS.contains(&token) {
            return *only;
        }
    }
    let sorted;
    let ins = match *input_keys {
        [a, b] if is_symmetric(key) => {
            sorted = [a.min(b), a.max(b)];
            &sorted[..]
        }
        _ => input_keys,
    };
    let bytes = (token.len() as u64)
        .to_le_bytes()
        .into_iter()
        .chain(token.bytes())
        .chain(ins.iter().flat_map(|k| k.to_le_bytes()));
    bytes.fold(OFFSET, |h, b| (h ^ u128::from(b)).wrapping_mul(PRIME))
}

/// `key` with a symmetric op's operands in structural-key order (smaller first); other nodes as
/// they are. `input_keys` are `key`'s inputs' structural keys, in input order.
// ponytail: equal keys of distinct operands (a 128-bit collision) keep the recorded order.
pub(crate) fn orient(key: NodeKey, input_keys: &[u128]) -> NodeKey {
    match key.inputs() {
        &[a, b] if swaps(&key, input_keys) => key.with_inputs(vec![b, a]),
        _ => key,
    }
}

/// `orient` would swap this node's two operands.
fn swaps(key: &NodeKey, input_keys: &[u128]) -> bool {
    matches!(*input_keys, [ka, kb] if kb < ka) && is_symmetric(key)
}

/// For each arena node, whether `orient` swaps its operands; DCE applies it while it copies the cone,
/// so the arena itself is never cloned.
#[allow(
    clippy::indexing_slicing,
    reason = "the store keeps each input below its node, so its key is already computed"
)]
fn symmetric_swaps(nodes: &[NodeKey]) -> Vec<bool> {
    let mut keys: Vec<u128> = Vec::with_capacity(nodes.len());
    let mut swap = Vec::with_capacity(nodes.len());
    let mut ins: Vec<u128> = Vec::new();
    for node in nodes {
        ins.clear();
        ins.extend(node.inputs().iter().map(|&i| keys[index(i)]));
        keys.push(structural_key(node, &node.token(), &ins));
        swap.push(swaps(node, &ins));
    }
    swap
}

/// `dead_code_elimination`'s remap entry for a node the pass dropped.
pub(crate) const DROPPED: usize = usize::MAX;

/// Reachability from the outputs (plan M4: DCE = reachability; never drops a node on a path to an
/// output). Returns the reachable nodes compacted into topological order, the remapped outputs,
/// and the `remap` vector itself (`DROPPED` for a node this pass dropped).
///
/// The order is the post-order walk from the outputs (in request order, inputs in order), so it
/// depends only on the outputs' cone, never on the order the arena recorded it in. With `swap`, a
/// node marked there is visited and kept with its two operands swapped.
#[allow(
    clippy::indexing_slicing,
    reason = "callers bound the outputs, and the store keeps each input below its node"
)]
pub(crate) fn dead_code_elimination(
    nodes: &[NodeKey],
    outputs: &[NodeId],
    swap: Option<&[bool]>,
) -> (Vec<NodeKey>, Vec<usize>, Vec<usize>) {
    let input = |i: usize, k: usize| {
        let ins = nodes[i].inputs();
        let k = if k < ins.len() && swap.is_some_and(|s| s[i]) {
            1 - k
        } else {
            k
        };
        ins.get(k).copied()
    };
    let mut remap = vec![DROPPED; nodes.len()];
    let mut kept: Vec<NodeKey> = Vec::new();
    // (node, next input to visit); a DAG never meets a node already on this path
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for &o in outputs {
        if remap[index(o)] == DROPPED {
            stack.push((index(o), 0));
        }
        while let Some(top) = stack.last_mut() {
            let (i, next) = *top;
            if let Some(inp) = input(i, next) {
                top.1 += 1;
                if remap[index(inp)] == DROPPED {
                    stack.push((index(inp), 0));
                }
            } else {
                stack.pop();
                remap[i] = kept.len();
                let new_inputs: Vec<NodeId> = (0..nodes[i].inputs().len())
                    .filter_map(|k| input(i, k))
                    .map(|x| remap[index(x)] as NodeId)
                    .collect();
                kept.push(nodes[i].with_inputs(new_inputs));
            }
        }
    }
    let out_idx = outputs.iter().map(|&o| remap[index(o)]).collect();
    (kept, out_idx, remap)
}

fn to_engine_graph(keys: &[NodeKey], outputs: &[usize]) -> EngineGraph {
    let nodes = keys
        .iter()
        .map(|k| EngineNode {
            token: k.token(),
            boundary: k.is_boundary(),
            inputs: k.inputs().iter().map(|&i| index(i)).collect(),
        })
        .collect();
    EngineGraph {
        nodes,
        outputs: outputs.to_vec(),
    }
}

/// Hash-cons identical (token, inputs) nodes — CSE as a plain pass. Returns the deduped graph and
/// the `remap` it already builds (input index -> deduped index).
#[allow(
    clippy::indexing_slicing,
    reason = "an EngineGraph's inputs and outputs index its own nodes, inputs before consumers"
)]
fn cse(graph: &EngineGraph) -> (EngineGraph, Vec<usize>) {
    let mut remap = vec![0usize; graph.nodes.len()];
    let mut seen: HashMap<(String, Vec<usize>), usize> = HashMap::new();
    let mut nodes: Vec<EngineNode> = Vec::new();
    for (i, node) in graph.nodes.iter().enumerate() {
        let inputs: Vec<usize> = node.inputs.iter().map(|&x| remap[x]).collect();
        let key = (node.token.clone(), inputs.clone());
        let idx = *seen.entry(key).or_insert_with(|| {
            nodes.push(EngineNode {
                token: node.token.clone(),
                boundary: node.boundary,
                inputs,
            });
            nodes.len() - 1
        });
        remap[i] = idx;
    }
    let outputs = graph.outputs.iter().map(|&o| remap[o]).collect();
    (EngineGraph { nodes, outputs }, remap)
}

// ---- union-find over op nodes ------------------------------------------------
struct Dsu {
    parent: Vec<usize>,
}
#[allow(
    clippy::indexing_slicing,
    reason = "parent holds positions in 0..n from new"
)]
impl Dsu {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }
    fn find(&mut self, x: usize) -> usize {
        let mut r = x;
        while self.parent[r] != r {
            r = self.parent[r];
        }
        let mut c = x;
        while self.parent[c] != c {
            let n = self.parent[c];
            self.parent[c] = r;
            c = n;
        }
        r
    }
    fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            // keep the smaller root so head selection (max index) is independent of union order
            self.parent[ra.max(rb)] = ra.min(rb);
        }
    }
}

/// Group maximal runs of ops between boundaries into `Stage` nodes (fusion never crosses a
/// boundary). `SingleUse`: an op fuses into its consumer only when it has exactly one use and that
/// use is an op. `Maximal`: an op additionally fuses when ALL of its consumers are ops in one
/// shared stage (a diamond inside an op region becomes one stage).
///
/// Also returns each input node's [`Landing`] — the component's reduced id plus, for a fused op,
/// its index in that stage's sorted member list. Both are already computed to build the stages.
#[allow(
    clippy::indexing_slicing,
    reason = "components reduce in topological order, so each input's component is mapped"
)]
fn stage_fusion(
    graph: &EngineGraph,
    templates: &HashMap<String, NodeKey>,
    mode: FusionMode,
) -> (Reduced, Vec<Landing>) {
    let n = graph.nodes.len();
    let comp_id: Vec<usize> = match mode {
        FusionMode::SingleUse => single_use_components(graph),
        FusionMode::Maximal => maximal_components(graph),
    };

    // build comp -> member node indices, each list ascending
    let mut comp_members: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, &c) in comp_id.iter().enumerate() {
        comp_members.entry(c).or_default().push(i);
    }

    // topological order of comps (by max member index = the comp's head/output)
    let mut comps: Vec<usize> = comp_members.keys().copied().collect();
    comps.sort_by_key(|c| comp_members[c].iter().max().copied());

    let mut reduced: Vec<NodeKey> = Vec::new();
    let mut comp_to_reduced: HashMap<usize, NodeId> = HashMap::new();
    let mut stages = 0usize;
    let mut boundary_nodes = 0usize;
    let mut landing: Vec<Landing> = vec![(0, None); n];

    for &comp in &comps {
        let members = &comp_members[&comp];
        let rid = reduced.len() as NodeId;
        if graph.nodes[comp].boundary {
            // a single boundary node -> reduced as itself
            let node = &graph.nodes[comp];
            let inputs: Vec<NodeId> = node
                .inputs
                .iter()
                .map(|&i| comp_to_reduced[&comp_id[i]])
                .collect();
            reduced.push(templates[&node.token].with_inputs(inputs));
            boundary_nodes += 1;
            landing[comp] = (rid, None);
        } else {
            reduced.push(fuse_stage(graph, members, &comp_id, &comp_to_reduced));
            stages += 1;
            for (member_index, &op) in members.iter().enumerate() {
                landing[op] = (rid, Some(member_index));
            }
        }
        comp_to_reduced.insert(comp, rid);
    }

    let outputs: Vec<NodeId> = graph
        .outputs
        .iter()
        .map(|&o| comp_to_reduced[&comp_id[o]])
        .collect();
    let reduced_nodes = reduced.len();
    (
        Reduced {
            nodes: reduced,
            outputs,
            report: ReductionReport {
                input_nodes: 0,
                reachable_nodes: 0,
                canonical_nodes: 0,
                stages,
                reduced_nodes,
                boundary_nodes,
            },
            // composed by `reduce_reachable`, which holds the other three passes' remaps
            node_map: Vec::new(),
        },
        landing,
    )
}

/// Each node's consumers, and whether it is an output.
#[allow(
    clippy::indexing_slicing,
    reason = "an EngineGraph's inputs and outputs index its own nodes, inputs before consumers"
)]
fn uses(graph: &EngineGraph) -> (Vec<Vec<usize>>, Vec<bool>) {
    let n = graph.nodes.len();
    let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, node) in graph.nodes.iter().enumerate() {
        for &inp in &node.inputs {
            consumers[inp].push(i);
        }
    }
    let mut is_output = vec![false; n];
    for &o in &graph.outputs {
        is_output[o] = true;
    }
    (consumers, is_output)
}

/// `FusionMode::SingleUse` components: ops whose single use is another op share a union-find
/// root; a boundary is its own component.
#[allow(
    clippy::indexing_slicing,
    reason = "an EngineGraph's inputs and outputs index its own nodes, inputs before consumers"
)]
fn single_use_components(graph: &EngineGraph) -> Vec<usize> {
    let (consumers, is_output) = uses(graph);
    let mut dsu = Dsu::new(graph.nodes.len());
    for (i, node) in graph.nodes.iter().enumerate() {
        if node.boundary {
            continue;
        }
        if consumers[i].len() == 1 && !is_output[i] {
            let c = consumers[i][0];
            if !graph.nodes[c].boundary {
                dsu.union(i, c);
            }
        }
    }
    // component id per node (ops -> dsu root; boundaries -> themselves)
    (0..graph.nodes.len())
        .map(|i| {
            if graph.nodes[i].boundary {
                i
            } else {
                dsu.find(i)
            }
        })
        .collect()
}

/// `FusionMode::Maximal` components, in one descending pass: a node's consumers all have higher
/// indices (topological order), so their components are final when the node is visited. An op
/// joins its consumers' stage iff every consumer is an op AND they all sit in one component;
/// otherwise (an output, a boundary consumer, or consumers in different stages) it heads its own
/// stage. Deterministic: a pure function of the (ordered) graph.
#[allow(
    clippy::indexing_slicing,
    reason = "an EngineGraph's inputs and outputs index its own nodes, inputs before consumers"
)]
fn maximal_components(graph: &EngineGraph) -> Vec<usize> {
    let (consumers, is_output) = uses(graph);
    let n = graph.nodes.len();
    let mut comp: Vec<usize> = (0..n).collect();
    for i in (0..n).rev() {
        if graph.nodes[i].boundary || is_output[i] || consumers[i].is_empty() {
            continue;
        }
        if consumers[i].iter().any(|&c| graph.nodes[c].boundary) {
            continue;
        }
        let c0 = comp[consumers[i][0]];
        if consumers[i].iter().all(|&c| comp[c] == c0) {
            comp[i] = c0;
        }
    }
    comp
}

/// The `Stage` for one op component; `ops` ascends, so an op's position in it is its member
/// index, and inputs from other components become the stage's input slots in first-seen order.
#[allow(
    clippy::indexing_slicing,
    reason = "inputs precede their consumers, so every outside input's component is already mapped"
)]
fn fuse_stage(
    graph: &EngineGraph,
    ops: &[usize],
    comp_id: &[usize],
    comp_to_reduced: &HashMap<usize, NodeId>,
) -> NodeKey {
    let local: HashMap<usize, usize> = ops.iter().enumerate().map(|(k, &v)| (v, k)).collect();
    let mut input_slots: Vec<usize> = Vec::new();
    let mut slot_of: HashMap<usize, usize> = HashMap::new();
    let mut members: Vec<StageOp> = Vec::new();
    for &op in ops {
        let refs = graph.nodes[op]
            .inputs
            .iter()
            .map(|&inp| {
                if let Some(&k) = local.get(&inp) {
                    StageRef::Member(k)
                } else {
                    let c = comp_id[inp];
                    let slot = *slot_of.entry(c).or_insert_with(|| {
                        input_slots.push(c);
                        input_slots.len() - 1
                    });
                    StageRef::Input(slot)
                }
            })
            .collect();
        members.push(StageOp {
            token: graph.nodes[op].token.clone(),
            inputs: refs,
        });
    }
    NodeKey::Stage {
        inputs: input_slots.iter().map(|&c| comp_to_reduced[&c]).collect(),
        members,
    }
}

#[cfg(test)]
#[cfg(not(loom))]
#[allow(
    clippy::many_single_char_names,
    reason = "test graphs name their nodes a, b, c as the plan's examples do"
)]
mod tests {
    use super::*;
    use crate::node::StageRef;
    use crate::param::{ParamMap, ParamValue};
    use crate::store::GraphStore;
    use std::collections::HashMap;

    fn pm(entries: Vec<(&str, ParamValue)>) -> ParamMap {
        ParamMap::new(
            entries
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
        )
    }
    fn empty() -> ParamMap {
        ParamMap::new(vec![])
    }

    // ---- a tiny deterministic interpreter (toy integer semantics) ------------
    fn apply_op(name: &str, vals: &[i64]) -> i64 {
        match name {
            "add" => vals.iter().sum(),
            "mul" => vals.iter().product(),
            "neg" => -vals[0],
            "inc" => vals[0] + 1,
            _ => vals[0], // identity for any other unary op
        }
    }
    fn op_name(token: &str) -> &str {
        token
            .strip_prefix("op|")
            .unwrap_or(token)
            .split('|')
            .next()
            .unwrap()
    }
    fn eval(nodes: &[NodeKey], outputs: &[NodeId], seeds: &HashMap<String, i64>) -> Vec<i64> {
        let mut vals = vec![0i64; nodes.len()];
        for (i, node) in nodes.iter().enumerate() {
            vals[i] = match node {
                NodeKey::Source { name, .. } => seeds[name],
                NodeKey::Op { name, inputs, .. } => {
                    let v: Vec<i64> = inputs.iter().map(|&x| vals[index(x)]).collect();
                    apply_op(name, &v)
                }
                NodeKey::Reduction { inputs, .. }
                | NodeKey::External { inputs, .. }
                | NodeKey::Exchange { inputs, .. }
                | NodeKey::Join { inputs, .. } => vals[index(inputs[0])],
                NodeKey::Stage { inputs, members } => {
                    let inv: Vec<i64> = inputs.iter().map(|&x| vals[index(x)]).collect();
                    let mut mv: Vec<i64> = Vec::new();
                    for op in members {
                        let ins: Vec<i64> = op
                            .inputs
                            .iter()
                            .map(|r| match r {
                                StageRef::Input(k) => inv[*k],
                                StageRef::Member(j) => mv[*j],
                            })
                            .collect();
                        mv.push(apply_op(op_name(&op.token), &ins));
                    }
                    *mv.last().unwrap()
                }
            };
        }
        outputs.iter().map(|&o| vals[index(o)]).collect()
    }

    #[test]
    fn chain_reduces_to_constant_stages_regardless_of_length() {
        for n in [10usize, 100, 1000] {
            let s = GraphStore::new();
            let src = s.add_source("x".into(), empty());
            let mut cur = src;
            for _ in 0..n {
                cur = s.add_op("inc".into(), vec![cur], empty()).unwrap();
            }
            s.mark_output(cur).unwrap();
            let (reduced, report) = s.reduce(&EggEngine::default());
            // source + exactly one fused stage, independent of n
            assert_eq!(reduced.node_count(), 2, "n={n}");
            assert_eq!(report.stages, 1);
            assert!(report.stages < 10);
        }
    }

    #[test]
    fn reduced_graph_matches_unreduced_semantics() {
        let s = GraphStore::new();
        let a = s.add_source("a".into(), empty());
        let b = s.add_source("b".into(), empty());
        let ab = s.add_op("add".into(), vec![a, b], empty()).unwrap();
        let inc = s.add_op("inc".into(), vec![ab], empty()).unwrap();
        let out = s.add_op("mul".into(), vec![inc, a], empty()).unwrap();
        s.mark_output(out).unwrap();

        let (nodes, outs) = s.snapshot();
        let (reduced, _) = s.reduce(&EggEngine::default());
        let (rnodes, routs) = reduced.snapshot();

        let seeds: HashMap<String, i64> = [("a".to_string(), 3i64), ("b".to_string(), 5i64)].into();
        // (a+b)+1)*a = (3+5+1)*3 = 27
        assert_eq!(eval(&nodes, &outs, &seeds), vec![27]);
        assert_eq!(eval(&rnodes, &routs, &seeds), eval(&nodes, &outs, &seeds));
    }

    #[test]
    fn dce_drops_unreachable_but_never_on_a_path_to_output() {
        let s = GraphStore::new();
        let a = s.add_source("a".into(), empty());
        let used = s.add_op("inc".into(), vec![a], empty()).unwrap();
        let _dead = s.add_op("neg".into(), vec![a], empty()).unwrap(); // never marked output
        s.mark_output(used).unwrap();
        let (nodes, outs) = s.snapshot();
        let (kept, _kout, _remap) = dead_code_elimination(&nodes, &outs, None);
        // a + used kept; dead dropped
        assert_eq!(kept.len(), 2);
        // every node on the path to the output survives
        let (reduced, _) = s.reduce(&EggEngine::default());
        assert_eq!(reduced.node_count(), 2); // source + stage(inc)
    }

    #[test]
    fn fusion_never_crosses_a_boundary() {
        let s = GraphStore::new();
        let src = s.add_source("x".into(), empty());
        let pre = s.add_op("inc".into(), vec![src], empty()).unwrap();
        let red = s.add_reduction("sum".into(), vec![pre], empty()).unwrap(); // boundary
        let post = s.add_op("inc".into(), vec![red], empty()).unwrap();
        s.mark_output(post).unwrap();
        let (reduced, report) = s.reduce(&EggEngine::default());
        // source, stage(pre), reduction, stage(post) -> 4 nodes; the reduction splits the stages
        assert_eq!(report.stages, 2);
        assert_eq!(reduced.node_count(), 4);
    }

    #[test]
    fn commuted_forms_merge_via_equality_saturation() {
        let s = GraphStore::new();
        let a = s.add_source("a".into(), empty());
        let b = s.add_source("b".into(), empty());
        let ab = s.add_op("add".into(), vec![a, b], empty()).unwrap();
        let ba = s.add_op("add".into(), vec![b, a], empty()).unwrap();
        assert_ne!(ab, ba); // distinct in the un-reduced graph
        s.mark_output(ab).unwrap();
        s.mark_output(ba).unwrap();
        let (reduced, report) = s.reduce(&EggEngine::default());
        // egg commutativity + CSE collapse a+b and b+a into ONE stage
        assert_eq!(report.stages, 1, "commuted adds should merge");
        assert_eq!(reduced.node_count(), 3); // a, b, one stage
    }

    #[test]
    fn additive_identity_is_simplified_away() {
        let s = GraphStore::new();
        let x = s.add_source("x".into(), empty());
        let zero = s
            .add_op(
                "add".into(),
                vec![x],
                pm(vec![
                    ("scalar", ParamValue::Float(0.0)),
                    ("side", ParamValue::Str("r".into())),
                ]),
            )
            .unwrap();
        s.mark_output(zero).unwrap();
        let (_reduced, report) = s.reduce(&EggEngine::default());
        // x + 0 -> x : no op remains, the output is the source itself (zero stages)
        assert_eq!(report.stages, 0);
    }

    #[test]
    fn node_map_composes_all_four_re_indexings() {
        // x -> a=inc(x) -> b=inc(a) -> id=b*1.0 (folded) -> out=neg(id); plus a dead branch.
        let s = GraphStore::new();
        let x = s.add_source("x".into(), empty());
        let a = s.add_op("inc".into(), vec![x], empty()).unwrap();
        let b = s.add_op("inc".into(), vec![a], empty()).unwrap();
        let id = s
            .add_op(
                "mul".into(),
                vec![b],
                pm(vec![
                    ("scalar", ParamValue::Float(1.0)),
                    ("side", ParamValue::Str("r".into())),
                ]),
            )
            .unwrap();
        let out = s.add_op("neg".into(), vec![id], empty()).unwrap();
        let dead = s.add_op("neg".into(), vec![x], empty()).unwrap();
        s.mark_output(out).unwrap();

        let (reduced, _) = s.reduce(&EggEngine::default());
        let map = reduced.node_map();
        assert_eq!(map.len(), s.node_count());
        assert_eq!(map[index(dead)], None, "DCE dropped it");
        let (src_id, src_member) = map[index(x)].unwrap();
        assert_eq!(
            src_member, None,
            "a source reduces to itself, not into a stage"
        );
        // the three surviving ops fuse into ONE stage, in dependency order; the identity op is
        // folded onto its input, so it lands exactly where `b` did (the post-DCE passes).
        let stage: Vec<_> = [a, b, id, out]
            .iter()
            .map(|&n| map[index(n)].unwrap())
            .collect();
        assert_ne!(stage[0].0, src_id);
        assert!(stage.iter().all(|&(node, _)| node == stage[0].0));
        assert_eq!(
            stage.iter().map(|&(_, m)| m).collect::<Vec<_>>(),
            vec![Some(0), Some(1), Some(1), Some(2)]
        );
        // the image really addresses the reduced store
        assert_eq!(reduced.node_count(), 2);
    }

    #[test]
    fn reduction_is_independent_of_recording_order_and_unrelated_nodes() {
        // `(x * 2)[x > 1]`, with the mask recorded before or after the product, optionally after an
        // unrelated op on `x`: one cone, so one reduced graph and one opt_level=0 cone.
        let build = |mask_first: bool, unrelated: bool| {
            let s = GraphStore::new();
            let x = s.add_source("x".into(), empty());
            if unrelated {
                s.add_op("neg".into(), vec![x], empty()).unwrap();
            }
            let (gt, mul) = if mask_first {
                let gt = s.add_op("gt".into(), vec![x], empty()).unwrap();
                (gt, s.add_op("mul".into(), vec![x], empty()).unwrap())
            } else {
                let mul = s.add_op("mul".into(), vec![x], empty()).unwrap();
                (s.add_op("gt".into(), vec![x], empty()).unwrap(), mul)
            };
            let out = s.add_op("getitem".into(), vec![mul, gt], empty()).unwrap();
            let (reduced, _) = s
                .reduce_with_outputs(&[out], &EggEngine::default(), FusionMode::SingleUse)
                .unwrap();
            let cone = s.cone(&[out]).unwrap();
            (
                crate::serialize::serialize(&reduced).unwrap(),
                crate::serialize::serialize(&cone).unwrap(),
            )
        };
        let fresh = build(false, false);
        assert_eq!(build(true, false), fresh);
        assert_eq!(build(false, true), fresh);
        assert_eq!(build(true, true), fresh);
        // control: a different cone (the product alone) serializes differently
        let s = GraphStore::new();
        let x = s.add_source("x".into(), empty());
        let mul = s.add_op("mul".into(), vec![x], empty()).unwrap();
        let (other, _) = s
            .reduce_with_outputs(&[mul], &EggEngine::default(), FusionMode::SingleUse)
            .unwrap();
        assert_ne!(crate::serialize::serialize(&other).unwrap(), fresh.0);
    }

    #[test]
    fn reduction_is_deterministic() {
        let build = || {
            let s = GraphStore::new();
            let a = s.add_source("a".into(), empty());
            let b = s.add_source("b".into(), empty());
            let c = s.add_op("add".into(), vec![a, b], empty()).unwrap();
            let d = s.add_op("inc".into(), vec![c], empty()).unwrap();
            s.mark_output(d).unwrap();
            s.reduce(&EggEngine::default()).0.to_dot()
        };
        assert_eq!(build(), build());
    }

    // ---- complex topologies (diamond / star / nested) — the dask-optimizer failure points -------

    fn seeds(pairs: &[(&str, i64)]) -> HashMap<String, i64> {
        pairs.iter().map(|(k, v)| (k.to_string(), *v)).collect()
    }

    #[test]
    fn diamond_shares_apex_and_round_trips() {
        // x -> a; a fans out to two DISTINCT branches that re-converge at out (a classic diamond).
        let s = GraphStore::new();
        let x = s.add_source("x".into(), empty());
        let a = s.add_op("inc".into(), vec![x], empty()).unwrap(); // apex, out-degree 2
        let l = s.add_op("inc".into(), vec![a], empty()).unwrap();
        let r = s.add_op("neg".into(), vec![a], empty()).unwrap();
        let out = s.add_op("add".into(), vec![l, r], empty()).unwrap();
        s.mark_output(out).unwrap();
        assert_eq!(s.node_count(), 5); // referencing `a` twice interns to ONE node (CSE), not two

        let (nodes, outs) = s.snapshot();
        let (reduced, report) = s.reduce(&EggEngine::default());
        let (rn, ro) = reduced.snapshot();
        let sd = seeds(&[("x", 5)]);
        // (x+1)+1 + -(x+1) = (x+2) - (x+1) = 1
        assert_eq!(eval(&nodes, &outs, &sd), vec![1]);
        assert_eq!(eval(&rn, &ro, &sd), eval(&nodes, &outs, &sd));
        // the fan-out apex is NOT duplicated into both branches: it stays its own stage
        assert_eq!(report.stages, 2); // stage(a) + stage(l, r, out)
        assert_eq!(reduced.node_count(), 3); // source + apex-stage + branch-stage
    }

    #[test]
    fn dce_keeps_a_node_reachable_via_two_paths() {
        // a diamond plus a genuinely dead branch off the apex; DCE keeps the whole diamond (the apex
        // is reachable via BOTH branches) and drops only the dead op.
        let s = GraphStore::new();
        let x = s.add_source("x".into(), empty());
        let a = s.add_op("inc".into(), vec![x], empty()).unwrap();
        let l = s.add_op("inc".into(), vec![a], empty()).unwrap();
        let r = s.add_op("neg".into(), vec![a], empty()).unwrap();
        let out = s.add_op("add".into(), vec![l, r], empty()).unwrap();
        let _dead = s.add_op("mul".into(), vec![a, x], empty()).unwrap(); // off the apex, not an output
        s.mark_output(out).unwrap();
        let (nodes, outs) = s.snapshot();
        let (kept, _, _) = dead_code_elimination(&nodes, &outs, None);
        assert_eq!(kept.len(), 5); // x, a, l, r, out kept; the dead mul dropped
        let sd = seeds(&[("x", 5)]);
        let (reduced, _) = s.reduce(&EggEngine::default());
        let (rn, ro) = reduced.snapshot();
        assert_eq!(eval(&rn, &ro, &sd), eval(&nodes, &outs, &sd));
    }

    #[test]
    fn star_fan_out_and_fan_in_round_trip_with_a_shared_hub() {
        // one hub fans out to N distinct consumers (each takes a distinct extra source), and they all
        // fan in to a single add. The hub is interned once and never duplicated.
        let n = 16usize;
        let s = GraphStore::new();
        let x = s.add_source("x".into(), empty());
        let hub = s.add_op("inc".into(), vec![x], empty()).unwrap();
        let names: Vec<String> = (0..n).map(|i| format!("s{i}")).collect();
        let mut leaves = Vec::new();
        for nm in &names {
            let si = s.add_source(nm.clone(), empty());
            leaves.push(s.add_op("add".into(), vec![hub, si], empty()).unwrap());
        }
        let out = s.add_op("add".into(), leaves.clone(), empty()).unwrap();
        s.mark_output(out).unwrap();

        let mut pairs = vec![("x", 2i64)];
        for nm in &names {
            pairs.push((nm.as_str(), 1));
        }
        let sd = seeds(&pairs);
        let (nodes, outs) = s.snapshot();
        let (reduced, _) = s.reduce(&EggEngine::default());
        let (rn, ro) = reduced.snapshot();
        // hub = x+1 = 3; each leaf = hub + 1 = 4; out = sum = n*4
        let expect = vec![i64::try_from(n).unwrap() * 4];
        assert_eq!(eval(&nodes, &outs, &sd), expect);
        assert_eq!(eval(&rn, &ro, &sd), expect);
        // the hub is a single shared node feeding all N leaves
        assert_eq!(
            nodes.iter().filter(|k| k.inputs().contains(&hub)).count(),
            n
        );
    }

    #[test]
    fn nested_stacked_diamonds_collapse_to_constant() {
        // D diamonds stacked: step(v) = (v+1) + -(v) = 1, so the tower is 1 for any x and any D>=1.
        // Stresses deep nesting + many fan-out apexes; must stay correct AND grow at most linearly.
        for d in [1usize, 4, 16, 64] {
            let s = GraphStore::new();
            let x = s.add_source("x".into(), empty());
            let mut v = x;
            for _ in 0..d {
                let l = s.add_op("inc".into(), vec![v], empty()).unwrap();
                let r = s.add_op("neg".into(), vec![v], empty()).unwrap();
                v = s.add_op("add".into(), vec![l, r], empty()).unwrap();
            }
            s.mark_output(v).unwrap();
            let (nodes, outs) = s.snapshot();
            let (reduced, _) = s.reduce(&EggEngine::default());
            let (rn, ro) = reduced.snapshot();
            let sd = seeds(&[("x", 7)]);
            assert_eq!(eval(&nodes, &outs, &sd), vec![1], "d={d}");
            assert_eq!(eval(&rn, &ro, &sd), vec![1], "d={d}");
            assert!(reduced.node_count() <= 3 * d + 2, "d={d}: no blow-up");
        }
    }

    #[test]
    fn complex_mixed_topology_round_trips_and_is_deterministic() {
        let build = || {
            let s = GraphStore::new();
            let a = s.add_source("a".into(), empty());
            let b = s.add_source("b".into(), empty());
            let hub = s.add_op("add".into(), vec![a, b], empty()).unwrap(); // a shared hub (fan-out 3)
            let l = s.add_op("inc".into(), vec![hub], empty()).unwrap();
            let r = s.add_op("neg".into(), vec![hub], empty()).unwrap();
            let d = s.add_op("add".into(), vec![l, r], empty()).unwrap(); // diamond off the hub
            let p = s.add_op("inc".into(), vec![hub], empty()).unwrap();
            let red = s.add_reduction("sum".into(), vec![p], empty()).unwrap(); // a boundary in a branch
            let post = s.add_op("mul".into(), vec![d, red], empty()).unwrap();
            s.mark_output(post).unwrap();
            s
        };
        let s = build();
        let (nodes, outs) = s.snapshot();
        let (reduced, _) = s.reduce(&EggEngine::default());
        let (rn, ro) = reduced.snapshot();
        let sd = seeds(&[("a", 3), ("b", 4)]);
        // hub=7; d=(7+1)+-(7)=1; p=8; red=8 (toy reduction passthrough); post=d*red=8
        let expected = eval(&nodes, &outs, &sd);
        assert_eq!(expected, vec![8]);
        assert_eq!(eval(&rn, &ro, &sd), expected);
        assert_eq!(
            build().reduce(&EggEngine::default()).0.to_dot(),
            build().reduce(&EggEngine::default()).0.to_dot()
        );
    }
}
