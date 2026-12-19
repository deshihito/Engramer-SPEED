//! `engramer-core`: Zero-dependency Pure Rust core for Engramer-SPEED.

pub mod crc32;
pub mod ffi;
pub mod fit_radix;
pub mod hash_table;
pub mod kkt_solver;
pub mod mmap_store;
pub mod scope_ac;
pub mod wal_store;

pub use fit_radix::{fit_from_docs, fit_from_flat_docs, fit_logits_row, FitError};
pub use hash_table::{BuildError, Slot, SwissTable, SwissTableView, MAX_FIXED_ORDER};
pub use kkt_solver::{solve_residual, solve_residual_prenormalized, KktError};
pub use mmap_store::{MmapStore, StoreError};
pub use scope_ac::{dot_f32_batch, ScopeMatcher};
pub use wal_store::{OnlineError, OnlineStore};

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    fn sample_table() -> SwissTable {
        let contexts = vec![1, 2, 0, 0, 1, 2, 3, 0, 9, 0, 0, 0];
        let lengths = vec![2u8, 3u8, 1u8];
        let csr_offsets = vec![0, 2, 3, 4];
        let csr_tokens = vec![10, 11, 20, 99];
        let csr_logits = vec![1.5, -0.5, 3.25, 4.0];
        SwissTable::from_csr(49_152, 4, &contexts, &lengths, csr_offsets, csr_tokens, csr_logits)
            .expect("build sample table")
    }

    #[test]
    fn backoff_lookup_longest_match_and_miss() {
        let tbl = sample_table();
        assert_eq!(tbl.lookup(&[7, 1, 2, 3]), Some((&[20u32][..], &[3.25f32][..])));
        assert_eq!(tbl.lookup(&[88, 1, 2]), Some((&[10u32, 11][..], &[1.5f32, -0.5][..])));
        assert_eq!(tbl.lookup(&[5, 6, 7, 9]), Some((&[99u32][..], &[4.0f32][..])));
        assert_eq!(tbl.lookup(&[5, 6, 7, 8]), None);
        assert_eq!(tbl.lookup(&[]), None);
    }

    #[test]
    fn duplicate_context_is_rejected() {
        let contexts = vec![1, 2, 0, 0, 1, 2, 0, 0];
        let lengths = vec![2, 2];
        let err = SwissTable::from_csr(100, 4, &contexts, &lengths, vec![0, 1, 2], vec![3, 4], vec![1.0, 2.0])
            .unwrap_err();
        assert_eq!(err, BuildError::DuplicateContext);
    }

    #[test]
    fn mmap_roundtrip_and_c_abi_batch() {
        let tbl = sample_table();
        let path = std::env::temp_dir().join("engramer_phase3_roundtrip.engram");
        MmapStore::save(&path, &tbl).expect("save .engram");

        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        unsafe {
            let h = ffi::engramer_open(c_path.as_ptr(), true);
            assert!(!h.is_null());

            // Batch of 3 rows (seq_len=3): [88, 1, 2] -> 2 hits; [5, 6, 8] -> miss; [1, 2, 3] -> 1 hit
            let batch_ids = [88u32, 1, 2, 5, 6, 8, 1, 2, 3];
            let mut out_rows = [0u32; 8];
            let mut out_toks = [0u32; 8];
            let mut out_deltas = [0.0f32; 8];
            let written = ffi::engramer_lookup_batch(
                h,
                batch_ids.as_ptr(),
                3,
                3,
                1.0,
                out_rows.as_mut_ptr(),
                out_toks.as_mut_ptr(),
                out_deltas.as_mut_ptr(),
                8,
            );
            assert_eq!(written, 3);
            assert_eq!(&out_rows[..3], &[0, 0, 2]);
            assert_eq!(&out_toks[..3], &[10, 11, 20]);
            assert_eq!(&out_deltas[..3], &[1.5, -0.5, 3.25]);
            ffi::engramer_close(h);
        }

        let _ = std::fs::remove_file(&path);
    }
}
