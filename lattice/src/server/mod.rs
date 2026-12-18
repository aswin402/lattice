//! Drop-in Integration Servers for LATTICE (`lattice mcp` and `lattice proxy`).
//!
//! Zero external async framework bloat: pure-Rust synchronous stdlib I/O (`stdin`/`stdout`
//! JSON-RPC 2.0 for MCP and multithreaded `std::net::TcpListener` HTTP/1.1 reverse proxy).

pub mod mcp;
pub mod proxy;

pub use mcp::McpServer;
pub use proxy::{LatticeProxy, ProxyConfig, ProxyStats};
