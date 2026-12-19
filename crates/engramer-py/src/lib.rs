//! PyO3 Python extension module wrapping `engramer-core`.

use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;

use engramer_core::{
    fit_from_flat_docs, solve_residual as rs_solve_residual, MmapStore, OnlineStore,
};

#[pyclass]
struct PyMmapStore {
    inner: MmapStore,
}

#[pymethods]
impl PyMmapStore {
    #[staticmethod]
    #[pyo3(signature = (path, verify_payload_crc = false))]
    fn open(path: &str, verify_payload_crc: bool) -> PyResult<Self> {
        let inner = MmapStore::open(path, verify_payload_crc)
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    #[getter]
    fn num_contexts(&self) -> u32 {
        self.inner.num_contexts()
    }

    #[getter]
    fn nnz(&self) -> u32 {
        self.inner.nnz()
    }

    fn lookup(&self, context: Vec<u32>) -> Option<(Vec<u32>, Vec<f32>)> {
        self.inner
            .lookup(&context)
            .map(|(t, l)| (t.to_vec(), l.to_vec()))
    }
}

#[pyclass]
struct PyOnlineStore {
    inner: OnlineStore,
}

#[pymethods]
impl PyOnlineStore {
    #[staticmethod]
    fn create(
        dir: &str,
        vocab_size: u32,
        min_order: u8,
        max_order: u8,
        min_count: u32,
        l1: f64,
    ) -> PyResult<Self> {
        let inner = OnlineStore::create(dir, vocab_size, min_order, max_order, min_count, l1)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn open(dir: &str) -> PyResult<Self> {
        let inner = OnlineStore::open(dir).map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    fn update(&mut self, docs: Vec<Vec<u32>>) -> PyResult<()> {
        let refs: Vec<&[u32]> = docs.iter().map(|d| d.as_slice()).collect();
        self.inner
            .update(&refs)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn lookup(&self, context: Vec<u32>) -> Option<(Vec<u32>, Vec<f32>)> {
        self.inner
            .lookup(&context)
            .map(|(t, l)| (t.to_vec(), l.to_vec()))
    }

    fn compact(&mut self) -> PyResult<()> {
        self.inner
            .compact()
            .map_err(|e| PyIOError::new_err(e.to_string()))
    }
}

#[pyfunction]
fn solve_residual_rs(
    logits: Vec<f32>,
    tokens: Vec<u32>,
    counts: Vec<f64>,
    l1: f64,
) -> PyResult<Vec<f32>> {
    rs_solve_residual(&logits, &tokens, &counts, l1)
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn fit_and_save_engram(
    path: &str,
    flat_tokens: Vec<u32>,
    doc_offsets: Vec<u32>,
    vocab_size: u32,
    min_order: u8,
    max_order: u8,
    min_count: u32,
    l1: f64,
) -> PyResult<(u32, usize)> {
    let tbl = fit_from_flat_docs(
        &flat_tokens,
        &doc_offsets,
        vocab_size,
        min_order,
        max_order,
        min_count,
        l1,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let n_ctx = tbl.num_contexts;
    let nnz = tbl.csr_tokens.len();
    MmapStore::save(path, &tbl).map_err(|e| PyIOError::new_err(e.to_string()))?;
    Ok((n_ctx, nnz))
}

#[pymodule]
fn _engramer_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMmapStore>()?;
    m.add_class::<PyOnlineStore>()?;
    m.add_function(wrap_pyfunction!(solve_residual_rs, m)?)?;
    m.add_function(wrap_pyfunction!(fit_and_save_engram, m)?)?;
    Ok(())
}
