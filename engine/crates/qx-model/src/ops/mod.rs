//! Typed GPU ops. One module per kernel family (and per parallel workstream).

pub mod hc_gdn;
pub mod matvec;
pub mod opt;
pub mod qsa;
