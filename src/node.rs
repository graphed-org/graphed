//! The IR node and its structural key (plan M1).
//!
//! A node *is* its structural key: two nodes with equal `NodeKey` are the same node and intern to
//! one `NodeId`. `External` carries a full `PayloadDescriptor` so external inputs are reproducibly
//! identified, and that descriptor participates in the structural identity (plan A.3.1 / M1).

use std::fmt;

use crate::param::ParamMap;

pub(crate) type NodeId = u64;

/// `id` as a position in an in-memory arena.
#[allow(
    clippy::cast_possible_truncation,
    reason = "ids index in-memory arenas and only 64-bit targets are built"
)]
pub(crate) const fn index(id: NodeId) -> usize {
    id as usize
}

/// Reproducibility metadata an `External` node carries (plan A.6 "Payload descriptor").
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PayloadDescriptor {
    pub kind: String,
    pub content_hash: String,
    pub framework: String,
    pub version: String,
    pub io_schema: String,
    pub preprocessing_ref: Option<String>,
}

/// A reference inside a fused `Stage`: either one of the stage's external inputs or an earlier
/// member op. This makes a Stage a self-contained, executable, hashable mini-DAG.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum StageRef {
    Input(usize),
    Member(usize),
}

/// One fused op inside a `Stage` (the M4 optimizer groups a maximal run of ops into a stage).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct StageOp {
    pub token: String,
    pub inputs: Vec<StageRef>,
}

/// The structural identity of a node. Equality/Hash here define interning.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum NodeKey {
    Source {
        name: String,
        params: ParamMap,
    },
    Op {
        name: String,
        params: ParamMap,
        inputs: Vec<NodeId>,
    },
    Reduction {
        name: String,
        params: ParamMap,
        inputs: Vec<NodeId>,
    },
    External {
        /// boxed: the largest variant's field, so the arena's every key would otherwise pay its size
        descriptor: Box<PayloadDescriptor>,
        params: ParamMap,
        inputs: Vec<NodeId>,
    },
    /// A fused run of ops between boundaries, produced by the M4 optimizer. `members` is the
    /// internal op-DAG (last member is the stage's output); `inputs` are the boundary nodes it
    /// consumes.
    Stage {
        inputs: Vec<NodeId>,
        members: Vec<StageOp>,
    },
    /// A pure data-movement boundary (plan M39 §2.1): its one logical input's rows are
    /// repartitioned according to `scheme` (hash|range|coalesce|split, key, parts, seed, …). Its
    /// identity IS its `scheme` `ParamMap` — it is NOT an `Op`, so it interns/CSEs like every node,
    /// ends a stage (fusion never crosses it), and survives reduction as itself.
    Exchange {
        scheme: ParamMap,
        inputs: Vec<NodeId>,
    },
    /// A local co-partitioned relational combine (plan M40 §2.1): its two inputs `[left, right]`
    /// (both co-partitioned `Exchange`es on the same key + `parts`) are joined per `scheme`
    /// (`how=inner|left|outer`, `on=<field>`). Like `Exchange` it is NOT an `Op`, so it interns/CSEs,
    /// ends a stage (fusion never crosses it), and survives reduction as itself. `inputs` is a flat
    /// `Vec` by the fixed `[left, right]` convention, which `with_inputs` preserves in order.
    Join {
        scheme: ParamMap,
        inputs: Vec<NodeId>,
    },
}

impl NodeKey {
    pub(crate) fn inputs(&self) -> &[NodeId] {
        match self {
            Self::Source { .. } => &[],
            Self::Op { inputs, .. }
            | Self::Reduction { inputs, .. }
            | Self::External { inputs, .. }
            | Self::Stage { inputs, .. }
            | Self::Exchange { inputs, .. }
            | Self::Join { inputs, .. } => inputs,
        }
    }

    /// True for boundary nodes (source / reduction / external / stage) — fusion never merges
    /// across these (plan A.6 boundary op).
    pub(crate) fn is_boundary(&self) -> bool {
        !matches!(self, Self::Op { .. })
    }

    /// The "operator" identity of a node, excluding inputs — the egg symbol and the key into the
    /// reconstruction table. Two structurally identical operators share a token; inputs are
    /// children in the e-graph, not part of the token.
    pub(crate) fn token(&self) -> String {
        use crate::param::escape_token as esc;
        match self {
            Self::Source { name, params } => with_params(format!("src|{}", esc(name)), params),
            Self::Op { name, params, .. } => with_params(format!("op|{}", esc(name)), params),
            Self::Reduction { name, params, .. } => {
                with_params(format!("red|{}", esc(name)), params)
            }
            Self::External {
                descriptor, params, ..
            } => with_params(
                format!(
                    "ext|{}|{}|{}|{}|{}|{}",
                    esc(&descriptor.kind),
                    esc(&descriptor.content_hash),
                    esc(&descriptor.framework),
                    esc(&descriptor.version),
                    esc(&descriptor.io_schema),
                    descriptor
                        .preprocessing_ref
                        .as_deref()
                        .map_or_else(|| "-".to_string(), |r| format!("+{}", esc(r)))
                ),
                params,
            ),
            // escaped member tokens hold no `;`/`=`, so `tok=refs;...` is injective over members
            Self::Stage { members, .. } => {
                let body: Vec<String> = members
                    .iter()
                    .map(|m| {
                        let refs: Vec<String> = m
                            .inputs
                            .iter()
                            .map(|r| match r {
                                StageRef::Input(i) => format!("i{i}"),
                                StageRef::Member(i) => format!("m{i}"),
                            })
                            .collect();
                        format!("{}={}", esc(&m.token), refs.join(","))
                    })
                    .collect();
                format!("stage|{}", body.join(";"))
            }
            // a non-`op|` prefix, so the optimizer's `boundary_from_token` treats it as a boundary;
            // the scheme is in the token so distinct schemes are distinct templates on reconstruction.
            Self::Exchange { scheme, .. } => with_params("exch".to_string(), scheme),
            // a non-`op|` prefix so `boundary_from_token` treats it as a boundary; the two ordered
            // inputs are e-graph children (build vs probe asymmetry preserved), the scheme is in the
            // token so distinct join types/keys are distinct templates on reconstruction.
            Self::Join { scheme, .. } => with_params("join".to_string(), scheme),
        }
    }

    /// Clone this node's operator identity with a fresh input list (used when rebuilding the
    /// reduced graph). Sources ignore inputs.
    pub(crate) fn with_inputs(&self, new_inputs: Vec<NodeId>) -> Self {
        match self {
            Self::Source { name, params } => Self::Source {
                name: name.clone(),
                params: params.clone(),
            },
            Self::Op { name, params, .. } => Self::Op {
                name: name.clone(),
                params: params.clone(),
                inputs: new_inputs,
            },
            Self::Reduction { name, params, .. } => Self::Reduction {
                name: name.clone(),
                params: params.clone(),
                inputs: new_inputs,
            },
            Self::External {
                descriptor, params, ..
            } => Self::External {
                descriptor: descriptor.clone(),
                params: params.clone(),
                inputs: new_inputs,
            },
            Self::Stage { members, .. } => Self::Stage {
                inputs: new_inputs,
                members: members.clone(),
            },
            Self::Exchange { scheme, .. } => Self::Exchange {
                scheme: scheme.clone(),
                inputs: new_inputs,
            },
            Self::Join { scheme, .. } => Self::Join {
                scheme: scheme.clone(),
                inputs: new_inputs,
            },
        }
    }

    /// Deterministic graphviz label (used by `to_dot`).
    pub(crate) fn label(&self) -> String {
        match self {
            Self::Source { name, params } => fmt_label("Source", name, params),
            Self::Op { name, params, .. } => fmt_label("Op", name, params),
            Self::Reduction { name, params, .. } => fmt_label("Reduction", name, params),
            Self::External {
                descriptor, params, ..
            } => {
                let base = format!(
                    "External {}:{} [{} {}]",
                    descriptor.kind,
                    descriptor.content_hash,
                    descriptor.framework,
                    descriptor.version
                );
                if params.is_empty() {
                    base
                } else {
                    format!("{base} {params}")
                }
            }
            Self::Stage { members, .. } => format!("Stage[{} members]", members.len()),
            Self::Exchange { scheme, .. } => {
                if scheme.is_empty() {
                    "Exchange".to_string()
                } else {
                    format!("Exchange {scheme}")
                }
            }
            Self::Join { scheme, .. } => {
                if scheme.is_empty() {
                    "Join".to_string()
                } else {
                    format!("Join {scheme}")
                }
            }
        }
    }
}

fn fmt_label(kind: &str, name: &str, params: &ParamMap) -> String {
    if params.is_empty() {
        format!("{kind} {name}")
    } else {
        format!("{kind} {name} {params}")
    }
}

/// Append a compact, injective, whitespace-free param encoding to a token prefix.
fn with_params(prefix: String, params: &ParamMap) -> String {
    if params.is_empty() {
        prefix
    } else {
        format!("{prefix}|{}", params.token())
    }
}

/// Decode an op-shaped token (`op|<name>` / `red|<name>`, optionally `|<params>`) back into its
/// `(kind, name, params)` parts — the inverse of `token()` for the tokens a fused `Stage` member
/// carries. This is what lets `GraphStore.nodes()` expose stage members as executable
/// (name, params) pairs for IR-driven evaluation, without changing the stage's structural identity
/// or the serialized form. Returns `None` for non-op tokens (sources/externals never fuse).
pub(crate) fn parse_op_token(token: &str) -> Option<(String, String, ParamMap)> {
    use crate::param::unescape_token;
    let mut parts = token.splitn(3, '|');
    let kind = parts.next()?;
    if kind != "op" && kind != "red" {
        return None;
    }
    let name = unescape_token(parts.next()?);
    let params = match parts.next() {
        Some(p) => ParamMap::from_token(p)?,
        None => ParamMap::new(vec![]),
    };
    Some((kind.to_string(), name, params))
}

impl fmt::Display for NodeKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.label())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::param::ParamValue;

    fn pm(entries: Vec<(&str, ParamValue)>) -> ParamMap {
        ParamMap::new(
            entries
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
        )
    }

    fn ext_desc() -> PayloadDescriptor {
        PayloadDescriptor {
            kind: "onnx".into(),
            content_hash: "abc".into(),
            framework: "onnxruntime".into(),
            version: "1.17".into(),
            io_schema: "(f)->(f)".into(),
            preprocessing_ref: None,
        }
    }

    #[test]
    fn exchange_and_join_are_input_bearing_boundaries() {
        let exch = NodeKey::Exchange {
            scheme: pm(vec![("parts", ParamValue::Int(4))]),
            inputs: vec![7],
        };
        let join = NodeKey::Join {
            scheme: pm(vec![("how", ParamValue::Str("inner".into()))]),
            inputs: vec![1, 2],
        };
        assert_eq!(exch.inputs(), &[7]);
        assert_eq!(join.inputs(), &[1, 2]);
        assert!(exch.is_boundary() && join.is_boundary());
        // non-`op|` token prefixes so the optimizer's boundary detection treats them as boundaries
        assert!(exch.token().starts_with("exch"));
        assert!(join.token().starts_with("join"));
        // with_inputs swaps inputs, preserves scheme + the [left, right] order
        let rejoined = join.with_inputs(vec![3, 4]);
        assert_eq!(rejoined.inputs(), &[3, 4]);
        match rejoined {
            NodeKey::Join { scheme, .. } => {
                assert_eq!(scheme, pm(vec![("how", ParamValue::Str("inner".into()))]));
            }
            _ => panic!("with_inputs must not change the variant"),
        }
        assert_eq!(exch.with_inputs(vec![9]).inputs(), &[9]);
    }

    #[test]
    fn labels_and_display_cover_every_boundary_branch() {
        // Exchange/Join labels: empty scheme -> bare name; non-empty -> "<Name> <scheme>"
        assert_eq!(
            NodeKey::Exchange {
                scheme: pm(vec![]),
                inputs: vec![0]
            }
            .label(),
            "Exchange"
        );
        assert!(NodeKey::Exchange {
            scheme: pm(vec![("parts", ParamValue::Int(2))]),
            inputs: vec![0]
        }
        .label()
        .starts_with("Exchange "));
        assert_eq!(
            NodeKey::Join {
                scheme: pm(vec![]),
                inputs: vec![0, 1]
            }
            .label(),
            "Join"
        );
        let j1 = NodeKey::Join {
            scheme: pm(vec![("how", ParamValue::Str("left".into()))]),
            inputs: vec![0, 1],
        };
        assert!(j1.label().starts_with("Join "));
        // Display delegates to label()
        assert_eq!(format!("{j1}"), j1.label());
        // External label with params (non-empty branch); Stage token
        let ext = NodeKey::External {
            descriptor: Box::new(ext_desc()),
            params: pm(vec![("k", ParamValue::Int(1))]),
            inputs: vec![],
        };
        assert!(ext.label().contains("External onnx"));
        assert_eq!(format!("{ext}"), ext.label());
        let stage = NodeKey::Stage {
            inputs: vec![1],
            members: vec![StageOp {
                token: "op|inc".into(),
                inputs: vec![StageRef::Input(0)],
            }],
        };
        assert_eq!(stage.token(), "stage|op%7Cinc=i0");
    }

    #[test]
    fn stage_tokens_separate_stages_that_differ_only_in_members() {
        let stage = |token: &str, inputs: Vec<StageRef>| NodeKey::Stage {
            inputs: vec![0],
            members: vec![StageOp {
                token: token.into(),
                inputs,
            }],
        };
        let neg = stage("op|neg", vec![StageRef::Input(0)]);
        assert_ne!(
            neg.token(),
            stage("op|abs", vec![StageRef::Input(0)]).token()
        );
        assert_ne!(
            neg.token(),
            stage("op|neg", vec![StageRef::Member(0)]).token()
        );
    }

    #[test]
    fn external_tokens_separate_descriptors_that_differ_in_any_field() {
        let ext = |kind: &str, content_hash: &str, preprocessing_ref: Option<&str>| {
            NodeKey::External {
                descriptor: Box::new(PayloadDescriptor {
                    kind: kind.into(),
                    content_hash: content_hash.into(),
                    preprocessing_ref: preprocessing_ref.map(Into::into),
                    ..ext_desc()
                }),
                params: pm(vec![]),
                inputs: vec![],
            }
            .token()
        };
        assert_ne!(ext("a|b", "c", None), ext("a", "b|c", None));
        assert_ne!(ext("a", "b", None), ext("a", "b", Some("-")));
    }

    #[test]
    fn parse_op_token_decodes_op_and_red_and_rejects_boundaries() {
        let (kind, name, params) = parse_op_token("op|inc").expect("op token decodes");
        assert_eq!((kind.as_str(), name.as_str()), ("op", "inc"));
        assert!(params.is_empty());
        // a `red|` token WITH a params suffix round-trips through ParamMap::from_token
        let pmap = pm(vec![("n", ParamValue::Int(5))]);
        let tok = format!("red|sum|{}", pmap.token());
        let (rk, rn, rp) = parse_op_token(&tok).expect("red token with params decodes");
        assert_eq!((rk.as_str(), rn.as_str()), ("red", "sum"));
        assert_eq!(rp, pmap);
        // boundary/source tokens are not op-shaped -> None
        assert!(parse_op_token("join").is_none());
        assert!(parse_op_token("exch").is_none());
    }
}
