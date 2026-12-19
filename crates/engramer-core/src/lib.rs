//! `engramer-core`: Zero-dependency Pure Rust core for Engramer-SPEED.

pub mod crc32;
pub mod ffi;
pub mod hash_table;
pub mod mmap_store;

pub use hash_table::{BuildError, Slot, SwissTable, SwissTableView, MAX_FIXED_ORDER};
pub use mmap_store::{MmapStore, StoreError};

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    fn sample_table() -> SwissTable {
        // 3 contexts: [1, 2] (len 2), [1, 2, 3] (len 3), [9] (len 1)
        let contexts = vec![
            1, 2, 0, 0, // row 0: [1, 2]
            1, 2, 3, 0, // row 1: [1, 2, 3]
            9, 0, 0, 0, // row 2: [9]
        ];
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
        // Exact 3-gram hit over [7, 1, 2, 3] -> matches [1, 2, 3]
        assert_eq!(tbl.lookup(&[7, 1, 2, 3]), Some((&[20u32][..], &[3.25f32][..])));
        // Backoff to 2-gram [1, 2]
        assert_eq!(tbl.lookup(&[88, 1, 2]), Some((&[10u32, 11][..], &[1.5f32, -0.5][..])));
        // Backoff to 1-gram [9]
        assert_eq!(tbl.lookup(&[5, 6, 7, 9]), Some((&[99u32][..], &[4.0f32][..])));
        // Miss pruned immediately by unigram bitset
        assert_eq!(tbl.lookup(&[5, 6, 7, 8]), None);
        // Empty context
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
    fn mmap_roundtrip_and_c_abi() {
        let tbl = sample_table();
        let path = std::env::temp_dir().join("engramer_phase1a_roundtrip.engram");
        MmapStore::save(&path, &tbl).expect("save .engram");

        let store = MmapStore::open(&path, true).expect("open .engram with CRC");
        assert_eq!(store.num_contexts(), 3);
        assert_eq!(store.nnz(), 4);
        assert_eq!(store.lookup(&[7, 1, 2, 3]), Some((&[20u32][..], &[3.25f32][..])));
        assert_eq!(store.lookup(&[88, 1, 2]), Some((&[10u32, 11][..], &[1.5f32, -0.5][..])));
        assert_eq!(store.lookup(&[5, 6, 7, 9]), Some((&[99u32][..], &[4.0f32][..])));
        assert_eq!(store.lookup(&[5, 6, 7, 8]), None);

        // Verify C-ABI roundtrip
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        unsafe {
            let h = ffi::engramer_open(c_path.as_ptr(), true);
            assert!(!h.is_null());
            assert_eq!(ffi::engramer_num_contexts(h), 3);
            assert_eq!(ffi::engramer_nnz(h), 4);
            let q = [88u32, 1, 2];
            let mut tok_ptr: *const u32 = std::ptr::null();
            let mut log_ptr: *const f32 = std::ptr::null();
            let n = ffi::engramer_lookup(h, q.as_ptr(), q.len(), &mut tok_ptr, &mut log_ptr);
            assert_eq!(n, 2);
            assert_eq!(std::slice::from_raw_parts(tok_ptr, n), &[10, 11]);
            assert_eq!(std::slice::from_raw_parts(log_ptr, n), &[1.5, -0.5]);
            ffi::engramer_close(h);
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn corrupt_crc_and_magic_are_detected() {
        let tbl = sample_table();
        let path = std::env::temp_dir().join("engramer_phase1a_corrupt.engram");
        MmapStore::save(&path, &tbl).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        // Corrupt magic
        let mut bad_magic = bytes.clone();
        bad_magic[0] ^= 0xFF;
        assert!(matches!(MmapStore::from_bytes(bad_magic, true), Err(StoreError::InvalidMagic)));

        // Corrupt header CRC
        let mut bad_hcrc = bytes.clone();
        bad_hcrc[63] ^= 0x01;
        assert!(matches!(
            MmapStore::from_bytes(bad_hcrc, false),
            Err(StoreError::CorruptHeaderChecksum { .. })
        ));

        // Corrupt payload byte
        let mut bad_payload = bytes.clone();
        bad_payload[70] ^= 0x01;
        assert!(matches!(
            MmapStore::from_bytes(bad_payload, true),
            Err(StoreError::CorruptPayloadChecksum { .. })
        ));

        // Truncated
        assert!(matches!(
            MmapStore::from_bytes(bytes[..16].to_vec(), false),
            Err(StoreError::TruncatedFile)
        ));
    }
}
