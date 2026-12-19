//! Zero-dependency single-pass Aho-Corasick `Scope` matcher with ASCII word-boundary guards
//! and batch dot-product scoring for semantic routing (Phase 3 / Issue #7).

use std::collections::VecDeque;

pub const SLOT_ENTITY: u8 = 1 << 0;
pub const SLOT_RELATION: u8 = 1 << 1;
pub const SLOT_NAMESPACE: u8 = 1 << 2;
pub const SLOT_EXCLUDE: u8 = 1 << 3;
pub const SLOT_CONFLICTS: u8 = 1 << 4;

#[derive(Clone, Debug)]
struct MatchRule {
    len: usize,
    slot_bit: u8,
    req_left_boundary: bool,
    req_right_boundary: bool,
}

#[derive(Clone, Debug, Default)]
struct AcNode {
    /// Compact transitions sorted by byte value.
    edges: Vec<(u8, usize)>,
    fail: usize,
    outputs: Vec<MatchRule>,
}

impl AcNode {
    #[inline]
    fn get(&self, b: u8) -> Option<usize> {
        self.edges
            .binary_search_by_key(&b, |&(k, _)| k)
            .ok()
            .map(|idx| self.edges[idx].1)
    }

    fn insert_edge(&mut self, b: u8, next: usize) {
        match self.edges.binary_search_by_key(&b, |&(k, _)| k) {
            Ok(idx) => self.edges[idx].1 = next,
            Err(idx) => self.edges.insert(idx, (b, next)),
        }
    }
}

/// Single-pass Aho-Corasick automaton evaluating all 5 `Scope` slot groups simultaneously.
#[derive(Clone, Debug)]
pub struct ScopeMatcher {
    nodes: Vec<AcNode>,
    defined_mask: u8,
}

#[inline]
fn is_ascii_lower(b: u8) -> bool {
    b.is_ascii_lowercase()
}

impl ScopeMatcher {
    /// Compile normalized lowercase UTF-8 term slices for all 5 `Scope` fields into one automaton.
    pub fn build(
        entity: &[&str],
        relation: &[&str],
        namespace: &[&str],
        exclude: &[&str],
        conflicts: &[&str],
    ) -> Self {
        let mut nodes = vec![AcNode::default()];
        let mut defined_mask = 0u8;

        let groups = [
            (entity, SLOT_ENTITY),
            (relation, SLOT_RELATION),
            (namespace, SLOT_NAMESPACE),
            (exclude, SLOT_EXCLUDE),
            (conflicts, SLOT_CONFLICTS),
        ];

        for (terms, slot_bit) in groups {
            if !terms.is_empty() {
                defined_mask |= slot_bit;
            }
            for &term in terms {
                let bytes = term.as_bytes();
                if bytes.is_empty() {
                    continue;
                }
                let mut cur = 0usize;
                for &b in bytes {
                    if let Some(nxt) = nodes[cur].get(b) {
                        cur = nxt;
                    } else {
                        let nxt = nodes.len();
                        nodes.push(AcNode::default());
                        nodes[cur].insert_edge(b, nxt);
                        cur = nxt;
                    }
                }
                nodes[cur].outputs.push(MatchRule {
                    len: bytes.len(),
                    slot_bit,
                    req_left_boundary: is_ascii_lower(bytes[0]),
                    req_right_boundary: is_ascii_lower(bytes[bytes.len() - 1]),
                });
            }
        }

        // BFS to build failure links and propagate output rules
        let mut queue = VecDeque::new();
        let root_edges: Vec<(u8, usize)> = nodes[0].edges.clone();
        for (_, child) in root_edges {
            nodes[child].fail = 0;
            queue.push_back(child);
        }

        while let Some(u) = queue.pop_front() {
            let edges: Vec<(u8, usize)> = nodes[u].edges.clone();
            for (b, v) in edges {
                let mut f = nodes[u].fail;
                while f != 0 && nodes[f].get(b).is_none() {
                    f = nodes[f].fail;
                }
                let fail_target = nodes[f].get(b).unwrap_or(0);
                nodes[v].fail = fail_target;
                let inherited = nodes[fail_target].outputs.clone();
                if !inherited.is_empty() {
                    nodes[v].outputs.extend(inherited);
                }
                queue.push_back(v);
            }
        }

        Self {
            nodes,
            defined_mask,
        }
    }

    /// Scan normalized UTF-8 `text` in a single pass and return a 5-bit match mask.
    #[inline]
    pub fn scan_mask(&self, text: &str) -> u8 {
        let bytes = text.as_bytes();
        let mut state = 0usize;
        let mut matched = 0u8;

        for (i, &b) in bytes.iter().enumerate() {
            while state != 0 && self.nodes[state].get(b).is_none() {
                state = self.nodes[state].fail;
            }
            if let Some(nxt) = self.nodes[state].get(b) {
                state = nxt;
            }
            for rule in &self.nodes[state].outputs {
                if (matched & rule.slot_bit) != 0 {
                    continue;
                }
                let start = i + 1 - rule.len;
                let left_ok = !rule.req_left_boundary
                    || start == 0
                    || !is_ascii_lower(bytes[start - 1]);
                let right_ok = !rule.req_right_boundary
                    || (i + 1) == bytes.len()
                    || !is_ascii_lower(bytes[i + 1]);
                if left_ok && right_ok {
                    matched |= rule.slot_bit;
                }
            }
            if matched == self.defined_mask {
                break;
            }
        }
        matched
    }

    /// Return `(entity, relation, namespace, conflicts)` scores matching `Scope.signature`
    /// plus `excluded: bool`.
    #[inline]
    pub fn evaluate(&self, text: &str) -> ([f32; 4], bool) {
        let m = self.scan_mask(text);
        let slot_val = |bit: u8| -> f32 {
            if (self.defined_mask & bit) == 0 {
                0.5
            } else if (m & bit) != 0 {
                1.0
            } else {
                0.0
            }
        };
        let conflict = if (self.defined_mask & SLOT_CONFLICTS) == 0 {
            0.0
        } else if (m & SLOT_CONFLICTS) != 0 {
            1.0
        } else {
            0.0
        };
        let excluded = (m & SLOT_EXCLUDE) != 0;
        (
            [
                slot_val(SLOT_ENTITY),
                slot_val(SLOT_RELATION),
                slot_val(SLOT_NAMESPACE),
                conflict,
            ],
            excluded,
        )
    }
}

/// Fast batch dot product `out[r] = dot(query, matrix[r * dim .. (r + 1) * dim])`.
#[inline]
pub fn dot_f32_batch(query: &[f32], matrix: &[f32], rows: usize, dim: usize, out: &mut [f32]) {
    debug_assert_eq!(query.len(), dim);
    debug_assert_eq!(matrix.len(), rows * dim);
    debug_assert_eq!(out.len(), rows);

    for r in 0..rows {
        let row = &matrix[r * dim..(r + 1) * dim];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let chunks = dim / 4;
        for c in 0..chunks {
            let base = c * 4;
            s0 += query[base] * row[base];
            s1 += query[base + 1] * row[base + 1];
            s2 += query[base + 2] * row[base + 2];
            s3 += query[base + 3] * row[base + 3];
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        for c in (chunks * 4)..dim {
            sum += query[c] * row[c];
        }
        out[r] = sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scope_matcher_handles_ascii_boundaries_and_japanese() {
        let sm = ScopeMatcher::build(
            &["badge", "pass", "バッジ"],
            &["color", "色"],
            &["room", "号室"],
            &["lab", "rent", "研究室"],
            &["door", "ドア"],
        );

        // 'rent' inside 'current' must NOT trigger exclude
        let (feats, excluded) = sm.evaluate("current badge color room 007");
        assert!(!excluded);
        assert_eq!(feats, [1.0, 1.0, 1.0, 0.0]);

        // Standalone 'rent' or Japanese '研究室' triggers exclude
        assert!(sm.evaluate("rent badge 007").1);
        assert!(sm.evaluate("007研究室のバッジの色").1);

        // Japanese slots + conflict
        let (ja_feats, ja_ex) = sm.evaluate("007号室のドアとバッジの色");
        assert!(!ja_ex);
        assert_eq!(ja_feats, [1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn batch_dot_product_accuracy() {
        let q = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        let mat = [
            1.0f32, 0.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 1.0, 1.0, 1.0,
        ];
        let mut out = [0.0f32; 2];
        dot_f32_batch(&q, &mat, 2, 5, &mut out);
        assert!((out[0] - 1.0).abs() < 1e-6);
        assert!((out[1] - 14.0).abs() < 1e-6);
    }
}
