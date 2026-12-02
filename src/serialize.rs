//! Versioned, deterministic, byte-identical serialization of the interned IR (plan M8).
//!
//! The **canonical durable form of a graph is this serialized IR** (plan A.3.1: "the serializable
//! IR — not cloudpickle — is the canonical durable representation"). The encoding is a compact
//! length-prefixed binary format with a version header. Determinism is structural: nodes are
//! written in interned-id order (already canonical from M1 hash-consing) and `ParamMap` entries are
//! key-sorted, so **identical graphs serialize to byte-identical output** (the M8 determinism gate)
//! and a round trip rebuilds a structurally identical store (same node count, same `to_dot`, same
//! bytes).

use crate::node::{NodeId, NodeKey, PayloadDescriptor, StageOp, StageRef};
use crate::param::{ParamMap, ParamValue};
use crate::store::GraphStore;

/// Format magic + version. Bumping the trailing byte is the versioning hook (plan M8: "versioned
/// deterministic Plan serialization"); a reader rejects any other magic.
const MAGIC: &[u8; 4] = b"GIR1";

// Node tags.
const T_SOURCE: u8 = 0;
const T_OP: u8 = 1;
const T_REDUCTION: u8 = 2;
const T_EXTERNAL: u8 = 3;
const T_STAGE: u8 = 4;
// M39: the Exchange boundary variant. Tag APPENDED (magic stays GIR1) so tags 0..4 encode
// byte-identically and the M8 determinism gate is untouched.
const T_EXCHANGE: u8 = 5;
// M40: the Join boundary variant. APPENDED for the same reason — tags 0..5 stay byte-identical, so
// M39/M8 blobs and their determinism gate are untouched; an old reader meeting T_JOIN fails loudly.
const T_JOIN: u8 = 6;

// Param value tags (mirror ParamValue order).
const P_INT: u8 = 0;
const P_FLOAT: u8 = 1;
const P_BOOL: u8 = 2;
const P_STR: u8 = 3;

// StageRef tags.
const R_INPUT: u8 = 0;
const R_MEMBER: u8 = 1;

/// Error from decoding a malformed or wrong-version byte string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DecodeError {
    BadMagic,
    Truncated,
    BadTag(&'static str, u8),
    BadUtf8,
    BadNodeRef(u64),
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadMagic => write!(f, "not a graphed IR blob (bad magic/version)"),
            Self::Truncated => write!(f, "truncated graphed IR blob"),
            Self::BadTag(what, t) => write!(f, "invalid {what} tag {t}"),
            Self::BadUtf8 => write!(f, "invalid utf-8 in graphed IR blob"),
            Self::BadNodeRef(i) => write!(f, "node reference {i} out of range"),
        }
    }
}

/// Error from encoding a length or index that does not fit the format's `u32` field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EncodeError(pub(crate) usize);

impl std::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} does not fit the graphed IR format's u32 field",
            self.0
        )
    }
}

// ---- writer -------------------------------------------------------------------------------------

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_len(out: &mut Vec<u8>, n: usize) -> Result<(), EncodeError> {
    put_u32(out, u32::try_from(n).map_err(|_| EncodeError(n))?);
    Ok(())
}
fn put_str(out: &mut Vec<u8>, s: &str) -> Result<(), EncodeError> {
    put_len(out, s.len())?;
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

fn put_params(out: &mut Vec<u8>, p: &ParamMap) -> Result<(), EncodeError> {
    let entries = p.entries();
    put_len(out, entries.len())?;
    for (k, v) in entries {
        put_str(out, k)?;
        match v {
            ParamValue::Int(i) => {
                out.push(P_INT);
                out.extend_from_slice(&i.to_le_bytes());
            }
            ParamValue::Float(x) => {
                out.push(P_FLOAT);
                // raw bits: a round trip reproduces the exact stored value (NaN canonicalization is
                // M1 interning's job, not the codec's).
                put_u64(out, x.to_bits());
            }
            ParamValue::Bool(b) => {
                out.push(P_BOOL);
                out.push(u8::from(*b));
            }
            ParamValue::Str(s) => {
                out.push(P_STR);
                put_str(out, s)?;
            }
        }
    }
    Ok(())
}

fn put_inputs(out: &mut Vec<u8>, inputs: &[u64]) -> Result<(), EncodeError> {
    put_len(out, inputs.len())?;
    for &i in inputs {
        put_u64(out, i);
    }
    Ok(())
}

/// Serialize the store's nodes (in id order) + its MARKED outputs into the canonical byte form.
pub(crate) fn serialize(store: &GraphStore) -> Result<Vec<u8>, EncodeError> {
    let outputs = store.outputs();
    serialize_with(store, &outputs)
}

/// `serialize` against an EXPLICIT output set (M22): the bytes flag exactly the requested
/// outputs, ignoring stored marks. The byte FORMAT is identical — `serialize` is this with the
/// marked set.
pub(crate) fn serialize_with(
    store: &GraphStore,
    outputs: &[NodeId],
) -> Result<Vec<u8>, EncodeError> {
    let (nodes, _) = store.snapshot();
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    put_len(&mut out, nodes.len())?;
    for node in &nodes {
        match node {
            NodeKey::Source { name, params } => {
                out.push(T_SOURCE);
                put_str(&mut out, name)?;
                put_params(&mut out, params)?;
            }
            NodeKey::Op {
                name,
                params,
                inputs,
            } => {
                out.push(T_OP);
                put_str(&mut out, name)?;
                put_params(&mut out, params)?;
                put_inputs(&mut out, inputs)?;
            }
            NodeKey::Reduction {
                name,
                params,
                inputs,
            } => {
                out.push(T_REDUCTION);
                put_str(&mut out, name)?;
                put_params(&mut out, params)?;
                put_inputs(&mut out, inputs)?;
            }
            NodeKey::External {
                descriptor,
                params,
                inputs,
            } => {
                out.push(T_EXTERNAL);
                put_str(&mut out, &descriptor.kind)?;
                put_str(&mut out, &descriptor.content_hash)?;
                put_str(&mut out, &descriptor.framework)?;
                put_str(&mut out, &descriptor.version)?;
                put_str(&mut out, &descriptor.io_schema)?;
                match &descriptor.preprocessing_ref {
                    Some(s) => {
                        out.push(1);
                        put_str(&mut out, s)?;
                    }
                    None => out.push(0),
                }
                put_params(&mut out, params)?;
                put_inputs(&mut out, inputs)?;
            }
            NodeKey::Exchange { scheme, inputs } => {
                out.push(T_EXCHANGE);
                put_params(&mut out, scheme)?;
                put_inputs(&mut out, inputs)?;
            }
            NodeKey::Join { scheme, inputs } => {
                out.push(T_JOIN);
                put_params(&mut out, scheme)?;
                put_inputs(&mut out, inputs)?;
            }
            NodeKey::Stage { inputs, members } => {
                out.push(T_STAGE);
                put_inputs(&mut out, inputs)?;
                put_len(&mut out, members.len())?;
                for m in members {
                    put_str(&mut out, &m.token)?;
                    put_len(&mut out, m.inputs.len())?;
                    for r in &m.inputs {
                        match r {
                            StageRef::Input(i) => {
                                out.push(R_INPUT);
                                put_len(&mut out, *i)?;
                            }
                            StageRef::Member(i) => {
                                out.push(R_MEMBER);
                                put_len(&mut out, *i)?;
                            }
                        }
                    }
                }
            }
        }
    }
    put_len(&mut out, outputs.len())?;
    for &o in outputs {
        put_u64(&mut out, o);
    }
    Ok(out)
}

// ---- reader -------------------------------------------------------------------------------------

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], DecodeError> {
        let end = self.pos.checked_add(n).ok_or(DecodeError::Truncated)?;
        let s = self.buf.get(self.pos..end).ok_or(DecodeError::Truncated)?;
        self.pos = end;
        Ok(s)
    }
    fn array<const N: usize>(&mut self) -> Result<[u8; N], DecodeError> {
        self.take(N)?.try_into().map_err(|_| DecodeError::Truncated)
    }
    /// An empty `Vec` for a decoded count, reserving no more than the bytes left: every element
    /// consumes at least one byte, and a hostile count must not size an allocation.
    fn vec_for<T>(&self, n: usize) -> Vec<T> {
        Vec::with_capacity(n.min(self.buf.len().saturating_sub(self.pos)))
    }
    fn u8(&mut self) -> Result<u8, DecodeError> {
        Ok(u8::from_le_bytes(self.array()?))
    }
    fn u32(&mut self) -> Result<u32, DecodeError> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> Result<u64, DecodeError> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    fn string(&mut self) -> Result<String, DecodeError> {
        let n = self.u32()? as usize;
        let b = self.take(n)?;
        std::str::from_utf8(b)
            .map(std::string::ToString::to_string)
            .map_err(|_| DecodeError::BadUtf8)
    }
    fn params(&mut self) -> Result<ParamMap, DecodeError> {
        let n = self.u32()? as usize;
        let mut entries = self.vec_for(n);
        for _ in 0..n {
            let k = self.string()?;
            let tag = self.u8()?;
            let v = match tag {
                P_INT => ParamValue::Int(i64::from_le_bytes(self.array()?)),
                P_FLOAT => ParamValue::Float(f64::from_bits(self.u64()?)),
                P_BOOL => ParamValue::Bool(self.u8()? != 0),
                P_STR => ParamValue::Str(self.string()?),
                other => return Err(DecodeError::BadTag("param", other)),
            };
            entries.push((k, v));
        }
        Ok(ParamMap::new(entries))
    }
    fn inputs(&mut self, max: u64) -> Result<Vec<u64>, DecodeError> {
        let n = self.u32()? as usize;
        let mut v = self.vec_for(n);
        for _ in 0..n {
            let i = self.u64()?;
            if i >= max {
                return Err(DecodeError::BadNodeRef(i));
            }
            v.push(i);
        }
        Ok(v)
    }
    /// One node record, whose inputs must refer to the `idx` nodes before it.
    fn node(&mut self, idx: u64) -> Result<NodeKey, DecodeError> {
        Ok(match self.u8()? {
            T_SOURCE => {
                let name = self.string()?;
                let params = self.params()?;
                NodeKey::Source { name, params }
            }
            T_OP => {
                let name = self.string()?;
                let params = self.params()?;
                let inputs = self.inputs(idx)?;
                NodeKey::Op {
                    name,
                    params,
                    inputs,
                }
            }
            T_REDUCTION => {
                let name = self.string()?;
                let params = self.params()?;
                let inputs = self.inputs(idx)?;
                NodeKey::Reduction {
                    name,
                    params,
                    inputs,
                }
            }
            T_EXTERNAL => {
                let kind = self.string()?;
                let content_hash = self.string()?;
                let framework = self.string()?;
                let version = self.string()?;
                let io_schema = self.string()?;
                let preprocessing_ref = if self.u8()? != 0 {
                    Some(self.string()?)
                } else {
                    None
                };
                let params = self.params()?;
                let inputs = self.inputs(idx)?;
                NodeKey::External {
                    descriptor: Box::new(PayloadDescriptor {
                        kind,
                        content_hash,
                        framework,
                        version,
                        io_schema,
                        preprocessing_ref,
                    }),
                    params,
                    inputs,
                }
            }
            T_EXCHANGE => {
                let scheme = self.params()?;
                let inputs = self.inputs(idx)?;
                NodeKey::Exchange { scheme, inputs }
            }
            T_JOIN => {
                let scheme = self.params()?;
                let inputs = self.inputs(idx)?;
                NodeKey::Join { scheme, inputs }
            }
            T_STAGE => {
                let inputs = self.inputs(idx)?;
                let members = self.stage_members()?;
                NodeKey::Stage { inputs, members }
            }
            other => return Err(DecodeError::BadTag("node", other)),
        })
    }
    /// A stage's member list, whose member refs must point at earlier members.
    fn stage_members(&mut self) -> Result<Vec<StageOp>, DecodeError> {
        let n_members = self.u32()? as usize;
        let mut members = self.vec_for(n_members);
        for m_idx in 0..n_members {
            let token = self.string()?;
            let n_refs = self.u32()? as usize;
            let mut refs = self.vec_for(n_refs);
            for _ in 0..n_refs {
                let rtag = self.u8()?;
                let v = self.u32()? as usize;
                refs.push(match rtag {
                    R_INPUT => StageRef::Input(v),
                    R_MEMBER => {
                        if v >= m_idx {
                            return Err(DecodeError::BadNodeRef(v as u64));
                        }
                        StageRef::Member(v)
                    }
                    other => return Err(DecodeError::BadTag("stage-ref", other)),
                });
            }
            members.push(StageOp {
                token,
                inputs: refs,
            });
        }
        Ok(members)
    }
}

/// Decode the canonical byte form back into a freshly interned store. Because nodes are written in
/// dependency order and re-interned in that order, the rebuilt store has identical ids, so a
/// re-serialize is byte-identical to the input (asserted by the round-trip tests).
pub(crate) fn deserialize(data: &[u8]) -> Result<GraphStore, DecodeError> {
    let mut r = Reader::new(data);
    if r.take(4)? != MAGIC {
        return Err(DecodeError::BadMagic);
    }
    let n_nodes = u64::from(r.u32()?);
    let store = GraphStore::new();
    for idx in 0..n_nodes {
        let key = r.node(idx)?;
        store
            .add_key(key)
            .map_err(|e| DecodeError::BadNodeRef(e.0))?;
    }
    let n_out = r.u32()? as usize;
    for _ in 0..n_out {
        let o = r.u64()?;
        store
            .mark_output(o)
            .map_err(|e| DecodeError::BadNodeRef(e.0))?;
    }
    Ok(store)
}

#[cfg(test)]
#[cfg(not(loom))]
mod tests {
    use super::*;
    use crate::param::ParamValue::{Float, Int, Str};

    fn pm(entries: Vec<(&str, ParamValue)>) -> ParamMap {
        ParamMap::new(
            entries
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
        )
    }

    fn sample() -> GraphStore {
        let s = GraphStore::new();
        let src = s.add_source("events".into(), pm(vec![("uri", Str("f.root".into()))]));
        let pt = s.add_op("pt".into(), vec![src], pm(vec![])).unwrap();
        let cut = s
            .add_op("gt".into(), vec![pt], pm(vec![("thr", Float(30.0))]))
            .unwrap();
        let d = PayloadDescriptor {
            kind: "onnx".into(),
            content_hash: "abc".into(),
            framework: "ort".into(),
            version: "1.17".into(),
            io_schema: "f32->f32".into(),
            preprocessing_ref: Some("pre".into()),
        };
        let nn = s
            .add_external(d, vec![cut], pm(vec![("k", Int(2))]))
            .unwrap();
        let red = s.add_reduction("sum".into(), vec![nn], pm(vec![])).unwrap();
        s.mark_output(red).unwrap();
        s
    }

    #[test]
    fn roundtrip_is_byte_identical() {
        let g = sample();
        let bytes = serialize(&g).unwrap();
        let g2 = deserialize(&bytes).unwrap();
        assert_eq!(g.node_count(), g2.node_count());
        assert_eq!(g.to_dot(), g2.to_dot());
        assert_eq!(
            bytes,
            serialize(&g2).unwrap(),
            "re-serialize must be byte-identical"
        );
    }

    #[test]
    fn identical_graphs_serialize_identically() {
        assert_eq!(serialize(&sample()).unwrap(), serialize(&sample()).unwrap());
    }

    #[test]
    fn stage_nodes_roundtrip() {
        // a reduced graph carries Stage nodes; they must survive the codec too.
        let g = sample();
        let (reduced, _) = g.reduce(&crate::optimizer::EggEngine::default());
        let bytes = serialize(&reduced).unwrap();
        let back = deserialize(&bytes).unwrap();
        assert_eq!(reduced.to_dot(), back.to_dot());
        assert_eq!(bytes, serialize(&back).unwrap());
    }

    #[test]
    fn rejects_bad_magic_and_truncation() {
        assert_eq!(deserialize(b"XXXX").err(), Some(DecodeError::BadMagic));
        let mut bytes = serialize(&sample()).unwrap();
        bytes.truncate(bytes.len() - 1);
        assert_eq!(deserialize(&bytes).err(), Some(DecodeError::Truncated));
    }

    /// Exercises what `sample()` never needs: a `Bool` param, an `External` with no
    /// `preprocessing_ref`, `Exchange`/`Join` boundaries, and a `Stage` with a real
    /// `StageRef::Member` back-reference — every writer/reader arm `sample()` leaves cold.
    fn sample_with_boundaries() -> GraphStore {
        use crate::param::ParamValue::Bool;
        let s = GraphStore::new();
        let src = s.add_source("events".into(), pm(vec![("flag", Bool(true))]));
        let d = PayloadDescriptor {
            kind: "onnx".into(),
            content_hash: "abc".into(),
            framework: "ort".into(),
            version: "1.17".into(),
            io_schema: "f32->f32".into(),
            preprocessing_ref: None,
        };
        let ext = s.add_external(d, vec![src], pm(vec![])).unwrap();
        let exch = s
            .add_exchange(vec![ext], pm(vec![("parts", Int(4))]))
            .unwrap();
        let exch2 = s
            .add_exchange(
                vec![ext],
                pm(vec![("parts", Int(4)), ("side", Str("r".into()))]),
            )
            .unwrap();
        let join = s
            .add_join(
                vec![exch, exch2],
                pm(vec![("how", Str("inner".into())), ("on", Str("id".into()))]),
            )
            .unwrap();
        // a hand-built Stage whose second member refers back to its first via StageRef::Member —
        // `reduce()`'s own stages don't reliably exercise that reader/writer arm.
        let stage = s
            .add_key(NodeKey::Stage {
                inputs: vec![join],
                members: vec![
                    StageOp {
                        token: "op|a".into(),
                        inputs: vec![StageRef::Input(0)],
                    },
                    StageOp {
                        token: "op|b".into(),
                        inputs: vec![StageRef::Member(0)],
                    },
                ],
            })
            .unwrap();
        s.mark_output(stage).unwrap();
        s
    }

    #[test]
    fn boundary_and_stage_member_ref_nodes_roundtrip() {
        let g = sample_with_boundaries();
        let bytes = serialize(&g).unwrap();
        let back = deserialize(&bytes).unwrap();
        assert_eq!(g.to_dot(), back.to_dot());
        assert_eq!(
            bytes,
            serialize(&back).unwrap(),
            "re-serialize must be byte-identical"
        );
    }

    #[test]
    fn decode_error_display_messages() {
        assert_eq!(
            DecodeError::BadMagic.to_string(),
            "not a graphed IR blob (bad magic/version)"
        );
        assert_eq!(
            DecodeError::Truncated.to_string(),
            "truncated graphed IR blob"
        );
        assert_eq!(
            DecodeError::BadTag("node", 99).to_string(),
            "invalid node tag 99"
        );
        assert_eq!(
            DecodeError::BadUtf8.to_string(),
            "invalid utf-8 in graphed IR blob"
        );
        assert_eq!(
            DecodeError::BadNodeRef(7).to_string(),
            "node reference 7 out of range"
        );
    }

    #[test]
    fn rejects_an_unknown_top_level_node_tag() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        put_u32(&mut bytes, 1); // one node
        bytes.push(99); // not any known T_* tag
        assert_eq!(
            deserialize(&bytes).err(),
            Some(DecodeError::BadTag("node", 99))
        );
    }

    #[test]
    fn rejects_an_unknown_param_tag() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        put_u32(&mut bytes, 1);
        bytes.push(T_SOURCE);
        put_str(&mut bytes, "src").unwrap();
        put_u32(&mut bytes, 1); // one param
        put_str(&mut bytes, "k").unwrap();
        bytes.push(99); // not any known P_* tag
        assert_eq!(
            deserialize(&bytes).err(),
            Some(DecodeError::BadTag("param", 99))
        );
    }

    #[test]
    fn rejects_an_out_of_range_input_reference() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        put_u32(&mut bytes, 1); // one node: an Op referencing input 0, but it's node index 0
        bytes.push(T_OP);
        put_str(&mut bytes, "f").unwrap();
        put_u32(&mut bytes, 0); // no params
        put_inputs(&mut bytes, &[0]).unwrap();
        assert_eq!(deserialize(&bytes).err(), Some(DecodeError::BadNodeRef(0)));
    }

    #[test]
    fn rejects_an_unknown_stage_ref_tag() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        put_u32(&mut bytes, 1);
        bytes.push(T_STAGE);
        put_inputs(&mut bytes, &[]).unwrap();
        put_u32(&mut bytes, 1); // one member
        put_str(&mut bytes, "op|a").unwrap();
        put_u32(&mut bytes, 1); // one ref
        bytes.push(99); // not R_INPUT/R_MEMBER
        put_u32(&mut bytes, 0);
        assert_eq!(
            deserialize(&bytes).err(),
            Some(DecodeError::BadTag("stage-ref", 99))
        );
    }

    #[test]
    fn rejects_a_self_referencing_stage_member() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        put_u32(&mut bytes, 1);
        bytes.push(T_STAGE);
        put_inputs(&mut bytes, &[]).unwrap();
        put_u32(&mut bytes, 1); // one member, referring to itself
        put_str(&mut bytes, "op|a").unwrap();
        put_u32(&mut bytes, 1);
        bytes.push(R_MEMBER);
        put_u32(&mut bytes, 0);
        assert_eq!(deserialize(&bytes).err(), Some(DecodeError::BadNodeRef(0)));
    }

    #[test]
    fn rejects_an_out_of_range_output_mark() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        put_u32(&mut bytes, 0); // no nodes
        put_u32(&mut bytes, 1); // one output, referencing a node that doesn't exist
        put_u64(&mut bytes, 5);
        assert_eq!(deserialize(&bytes).err(), Some(DecodeError::BadNodeRef(5)));
    }

    #[test]
    fn negative_ints_roundtrip_bit_exactly() {
        let s = GraphStore::new();
        let src = s.add_source("e".into(), pm(vec![("lo", Int(i64::MIN)), ("m", Int(-7))]));
        s.mark_output(src).unwrap();
        let back = deserialize(&serialize(&s).unwrap()).unwrap();
        assert_eq!(back.snapshot(), s.snapshot());
    }

    #[test]
    fn a_length_beyond_u32_is_an_encode_error() {
        let too_long = usize::try_from(u64::from(u32::MAX) + 1).unwrap();
        let mut out = Vec::new();
        assert_eq!(put_len(&mut out, too_long), Err(EncodeError(too_long)));
        assert_eq!(out, Vec::<u8>::new());
        assert_eq!(
            EncodeError(too_long).to_string(),
            "4294967296 does not fit the graphed IR format's u32 field"
        );
    }

    #[test]
    fn a_hostile_count_reserves_at_most_the_remaining_bytes() {
        let buf = [0u8; 16];
        let r = Reader::new(&buf);
        assert!(r.vec_for::<u8>(u32::MAX as usize).capacity() <= buf.len());
    }

    #[test]
    fn rejects_invalid_utf8_in_a_string_field() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        put_u32(&mut bytes, 1);
        bytes.push(T_SOURCE);
        put_u32(&mut bytes, 1); // a 1-byte "name" that is not valid UTF-8
        bytes.push(0xFF);
        assert_eq!(deserialize(&bytes).err(), Some(DecodeError::BadUtf8));
    }
}
