//! # Nexus-Bridge: High-Throughput Telemetry Orchestrator
//!
//! The Rust half of AION-CORE's ingestion layer. This binary owns the
//! hot path: accepting telemetry over a Unix Domain Socket, authenticating
//! each connection with a 32-byte nonce challenge, and flushing records
//! into DuckDB through a bounded MPSC channel.
//!
//! ## Why Rust?
//! The IPC layer must sustain 20K packets/second without introducing GIL
//! contention into the Python inference pipeline. By isolating socket I/O
//! and DuckDB writes in a Tokio runtime, we guarantee that the Python
//! Perceptor never competes for CPU time with the data plane.
//!
//! ## Backpressure Protocol
//! When the MPSC channel saturates (8192 records), the handler returns an
//! explicit `{"status":"backpressure"}` instead of silently dropping data.
//! The Python bridge implements exponential backoff in response, creating
//! a cooperative flow-control loop without any shared-memory coordination.
//!
//! Target: AMD Ryzen 5 PRO 4650U (Zen 2) | Fedora Linux | 16GB RAM

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use chrono::Utc;
use dashmap::DashMap;
use duckdb::{params, Connection};
use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use rand::Rng;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixListener;
use tokio::sync::{mpsc, watch};
use tracing::{debug, error, info, warn};
use uuid::Uuid;

// ---------------------------------------------------------------------------
// Capacity & Timing Constants
// Tuned for 16GB RAM / 6-core Zen 2. The channel size of 8192 balances
// memory footprint (~2MB at ~256B per record) against burst absorption.
// ---------------------------------------------------------------------------

const PHYSICAL_CORES: usize = 6;
const CHANNEL_CAPACITY: usize = 8192;
const FLUSH_BATCH_SIZE: usize = 1000;
const FLUSH_INTERVAL_MS: u64 = 5000;
const MAX_MSG_SIZE: usize = 65536;
const HANDSHAKE_NONCE_SIZE: usize = 32;
const SHUTDOWN_DRAIN_TIMEOUT_SEC: u64 = 10;

// Reject payloads containing SQL metacharacters. Defense-in-depth: DuckDB
// uses parameterized queries, but we filter at the edge as a second line.
const INJECTION_PATTERNS: &[&str] = &[
    "; DROP", "; DELETE", "; UPDATE", "; INSERT",
    "UNION SELECT", "UNION ALL SELECT", "--", "/*",
    "xp_cmdshell", "EXEC(",
];

// ============================================================================
// Configuration (loaded from environment / config)
// ============================================================================

fn resolve_socket_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR") {
        PathBuf::from(xdg).join("aion")
    } else {
        PathBuf::from("/run/user")
            .join(unsafe { libc::getuid() }.to_string())
            .join("aion")
    }
}

fn resolve_socket_path() -> PathBuf {
    resolve_socket_dir().join("nexus.sock")
}

fn resolve_db_path() -> PathBuf {
    std::env::var("AION_WORKSPACE")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."))
        .join("aion_core/storage/lake/aion.duckdb")
}

fn resolve_watch_dir() -> PathBuf {
    std::env::var("AION_WORKSPACE")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."))
        .join("data/raw")
}

fn resolve_schema_path() -> PathBuf {
    std::env::var("AION_WORKSPACE")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."))
        .join("aion_core/storage/schema.sql")
}

// ============================================================================
// Data Models
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetryRecord {
    pub event_id: String,
    pub timestamp: String,
    pub source: String,
    pub event_type: String,
    pub severity: String,
    pub metric_value: Option<f64>,
    pub metric_unit: Option<String>,
    pub metadata: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IpcMessage {
    pub msg_type: String,
    pub payload: serde_json::Value,
}

#[derive(Debug, Default)]
pub struct PipelineMetrics {
    pub records_ingested: std::sync::atomic::AtomicU64,
    pub records_flushed: std::sync::atomic::AtomicU64,
    pub errors: std::sync::atomic::AtomicU64,
    pub sanitization_rejections: std::sync::atomic::AtomicU64,
}

// ============================================================================
// Input Sanitization
// ============================================================================

/// Validates JSON payloads against SQL injection patterns and structural limits.
fn sanitize_payload(value: &serde_json::Value) -> Result<()> {
    let raw = value.to_string();
    if raw.len() > MAX_MSG_SIZE {
        bail!("Payload exceeds maximum size of {} bytes", MAX_MSG_SIZE);
    }
    let upper = raw.to_uppercase();
    for pattern in INJECTION_PATTERNS {
        if upper.contains(pattern) {
            bail!("Sanitization rejected: payload contains forbidden pattern '{}'", pattern);
        }
    }
    validate_json_depth(value, 0, 10)?;
    Ok(())
}

fn validate_json_depth(value: &serde_json::Value, depth: usize, max: usize) -> Result<()> {
    if depth > max {
        bail!("JSON depth exceeds maximum of {}", max);
    }
    match value {
        serde_json::Value::Object(map) => {
            for v in map.values() {
                validate_json_depth(v, depth + 1, max)?;
            }
        }
        serde_json::Value::Array(arr) => {
            for v in arr {
                validate_json_depth(v, depth + 1, max)?;
            }
        }
        _ => {}
    }
    Ok(())
}

// ============================================================================
// DuckDB Data-Lake Connector (Hardened)
// ============================================================================

pub struct DataLakeConnector {
    db_path: PathBuf,
}

impl DataLakeConnector {
    pub fn new(db_path: impl AsRef<Path>) -> Self {
        Self { db_path: db_path.as_ref().to_path_buf() }
    }

    fn open_write(&self) -> Result<Connection> {
        std::fs::create_dir_all(self.db_path.parent().unwrap_or(Path::new(".")))?;
        let conn = Connection::open(&self.db_path)
            .context("Failed to open DuckDB connection")?;
        conn.execute_batch("SET memory_limit='4GB'; SET threads=6;")?;
        Ok(conn)
    }

    fn open_readonly(&self) -> Result<Connection> {
        let config = duckdb::Config::default()
            .access_mode(duckdb::AccessMode::ReadOnly)
            .context("Failed to configure DuckDB read-only mode")?;
        let conn = Connection::open_with_flags(&self.db_path, config)
            .context("Failed to open DuckDB read-only connection")?;
        conn.execute_batch("SET memory_limit='4GB'; SET threads=6;")?;
        Ok(conn)
    }

    pub fn initialize_schema(&self, schema_path: &Path) -> Result<()> {
        let conn = self.open_write()?;
        if schema_path.exists() {
            let sql = std::fs::read_to_string(schema_path)
                .context("Failed to read schema.sql")?;
            conn.execute_batch(&sql)
                .context("Failed to execute schema.sql")?;
            info!(path = %schema_path.display(), "Schema initialized from file");
        } else {
            warn!(path = %schema_path.display(), "Schema file not found, using inline fallback");
            conn.execute_batch(
                "CREATE TABLE IF NOT EXISTS telemetry_ingest (
                    event_id UUID NOT NULL PRIMARY KEY,
                    timestamp TIMESTAMPTZ NOT NULL,
                    source VARCHAR(128) NOT NULL,
                    event_type VARCHAR(64) NOT NULL,
                    severity VARCHAR(16) NOT NULL DEFAULT 'info',
                    metric_value DOUBLE,
                    metric_unit VARCHAR(32),
                    metadata JSON DEFAULT '{}',
                    ingested_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
                );"
            )?;
        }
        Ok(())
    }

    pub fn flush_batch(&self, records: &[TelemetryRecord]) -> Result<usize> {
        if records.is_empty() { return Ok(0); }
        let conn = self.open_write()?;
        let mut appender = conn.appender("telemetry_ingest")
            .context("Failed to create DuckDB appender")?;
        let mut count = 0;
        for rec in records {
            let metadata_str = rec.metadata.to_string();
            if let Err(e) = appender.append_row(params![
                rec.event_id,
                rec.timestamp,
                rec.source,
                rec.event_type,
                rec.severity,
                rec.metric_value,
                rec.metric_unit,
                metadata_str,
            ]) {
                error!(err = %e, event_id = %rec.event_id, "Failed to append record");
                continue;
            }
            count += 1;
        }
        appender.flush()?;
        info!(count, "Flushed batch to DuckDB");
        Ok(count)
    }

    pub fn query_records(&self, sql: &str) -> Result<Vec<TelemetryRecord>> {
        sanitize_payload(&serde_json::Value::String(sql.to_string()))?;
        let conn = self.open_readonly()?;
        let mut stmt = conn.prepare(sql)?;
        let records: Vec<TelemetryRecord> = stmt
            .query_map(params![], |row| {
                Ok(TelemetryRecord {
                    event_id: row.get::<_, String>(0)?,
                    timestamp: row.get::<_, String>(1)?,
                    source: row.get::<_, String>(2)?,
                    event_type: row.get::<_, String>(3)?,
                    severity: row.get::<_, String>(4).unwrap_or_else(|_| "info".into()),
                    metric_value: row.get::<_, Option<f64>>(5).unwrap_or(None),
                    metric_unit: row.get::<_, Option<String>>(6).unwrap_or(None),
                    metadata: serde_json::Value::String(
                        row.get::<_, String>(7).unwrap_or_default(),
                    ),
                })
            })?
            .filter_map(|r| r.ok())
            .collect();
        Ok(records)
    }
}

// ============================================================================
// Secure IPC Server
// ============================================================================

pub struct SecureIpcServer {
    socket_path: PathBuf,
    state: Arc<DashMap<String, serde_json::Value>>,
    metrics: Arc<PipelineMetrics>,
    ingest_tx: mpsc::Sender<TelemetryRecord>,
}

impl SecureIpcServer {
    pub fn new(
        socket_path: PathBuf,
        state: Arc<DashMap<String, serde_json::Value>>,
        metrics: Arc<PipelineMetrics>,
        ingest_tx: mpsc::Sender<TelemetryRecord>,
    ) -> Self {
        Self { socket_path, state, metrics, ingest_tx }
    }

    /// Bind socket with restrictive permissions via umask.
    fn bind_secure(&self) -> Result<UnixListener> {
        let sock_dir = self.socket_path.parent()
            .context("Socket path has no parent directory")?;
        std::fs::create_dir_all(sock_dir)?;

        // Set directory permissions to 0700
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(sock_dir,
                std::fs::Permissions::from_mode(0o700))?;
        }

        // Remove stale socket atomically (ignore ENOENT)
        let _ = std::fs::remove_file(&self.socket_path);

        // Set umask to 0077 before bind, then restore
        let old_umask = unsafe { libc::umask(0o077) };
        let listener = UnixListener::bind(&self.socket_path)
            .context("Failed to bind Unix Domain Socket");
        unsafe { libc::umask(old_umask); }

        let listener = listener?;
        info!(
            path = %self.socket_path.display(),
            "Secure IPC server bound (mode 0600)"
        );
        Ok(listener)
    }

    /// Perform nonce-based handshake authentication.
    async fn handshake(stream: &mut tokio::net::UnixStream) -> Result<bool> {
        let nonce: [u8; HANDSHAKE_NONCE_SIZE] = {
            let mut rng = rand::rng();
            rng.random()
        };

        // Send challenge nonce
        stream.write_all(&nonce).await
            .context("Failed to send handshake nonce")?;

        // Read client response with timeout
        let mut response = [0u8; HANDSHAKE_NONCE_SIZE];
        match tokio::time::timeout(
            Duration::from_secs(1),
            stream.read_exact(&mut response),
        ).await {
            Ok(Ok(_)) => {}
            Ok(Err(e)) => {
                debug!(err = %e, "Handshake read failed");
                return Ok(false);
            }
            Err(_) => {
                debug!("Handshake timed out");
                return Ok(false);
            }
        }

        // Verify: client should XOR nonce with shared secret
        let secret = std::env::var("AION_IPC_SECRET")
            .unwrap_or_else(|_| "aion-default-dev-secret-change-me!!".to_string());
        let secret_bytes = secret.as_bytes();
        let expected: Vec<u8> = nonce.iter().enumerate()
            .map(|(i, &b)| b ^ secret_bytes[i % secret_bytes.len()])
            .collect();

        Ok(response[..] == expected[..])
    }

    pub async fn serve(&self, mut shutdown_rx: watch::Receiver<bool>) -> Result<()> {
        let listener = self.bind_secure()?;

        loop {
            tokio::select! {
                biased;
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        info!("IPC server received shutdown signal");
                        break;
                    }
                }
                result = listener.accept() => {
                    match result {
                        Ok((mut stream, _)) => {
                            let state = Arc::clone(&self.state);
                            let metrics = Arc::clone(&self.metrics);
                            let tx = self.ingest_tx.clone();

                            tokio::spawn(async move {
                                // Handshake authentication
                                match Self::handshake(&mut stream).await {
                                    Ok(true) => {}
                                    Ok(false) => {
                                        warn!("IPC handshake failed — connection rejected");
                                        return;
                                    }
                                    Err(e) => {
                                        error!(err = %e, "Handshake error");
                                        return;
                                    }
                                }

                                // Read message (length-bounded)
                                let mut buf = vec![0u8; MAX_MSG_SIZE];
                                let n = match stream.read(&mut buf).await {
                                    Ok(n) if n > 0 => n,
                                    _ => {
                                        warn!("Empty read after handshake");
                                        return;
                                    }
                                };

                                // Deserialize
                                let msg: IpcMessage = match serde_json::from_slice(&buf[..n]) {
                                    Ok(m) => m,
                                    Err(e) => {
                                        error!(err = %e, "Malformed IPC message");
                                        metrics.errors.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                        let _ = stream.write_all(
                                            br#"{"status":"error","reason":"malformed"}"#
                                        ).await;
                                        return;
                                    }
                                };

                                // Sanitize payload
                                if let Err(e) = sanitize_payload(&msg.payload) {
                                    warn!(err = %e, "Payload sanitization failed");
                                    metrics.sanitization_rejections.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    let _ = stream.write_all(
                                        br#"{"status":"error","reason":"sanitization_failed"}"#
                                    ).await;
                                    return;
                                }

                                debug!(msg_type = %msg.msg_type, "Authenticated IPC message");

                                // Route by message type with backpressure awareness
                                let ack = match msg.msg_type.as_str() {
                                    "telemetry" => {
                                        match serde_json::from_value::<TelemetryRecord>(msg.payload.clone()) {
                                            Ok(rec) => {
                                                match tx.try_send(rec) {
                                                    Ok(()) => {
                                                        metrics.records_ingested.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                                        serde_json::json!({"status": "ok"})
                                                    }
                                                    Err(tokio::sync::mpsc::error::TrySendError::Full(_)) => {
                                                        warn!("Pipeline backpressure — channel full");
                                                        metrics.errors.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                                        serde_json::json!({"status": "backpressure", "reason": "channel_full"})
                                                    }
                                                    Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => {
                                                        error!("Pipeline channel closed unexpectedly");
                                                        serde_json::json!({"status": "error", "reason": "channel_closed"})
                                                    }
                                                }
                                            }
                                            Err(e) => {
                                                warn!(err = %e, "Failed to parse telemetry record");
                                                serde_json::json!({"status": "error", "reason": "parse_failed"})
                                            }
                                        }
                                    }
                                    _ => {
                                        state.insert(msg.msg_type.clone(), msg.payload);
                                        metrics.records_ingested.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                        serde_json::json!({"status": "ok"})
                                    }
                                };
                                let _ = stream.write_all(ack.to_string().as_bytes()).await;
                            });
                        }
                        Err(e) => error!(err = %e, "IPC accept error"),
                    }
                }
            }
        }

        // Cleanup socket on shutdown
        let _ = std::fs::remove_file(&self.socket_path);
        info!("IPC socket unlinked");
        Ok(())
    }
}

// ============================================================================
// DuckDB Writer Task (single consumer — prevents race conditions)
// ============================================================================

async fn duckdb_writer_task(
    connector: Arc<DataLakeConnector>,
    mut rx: mpsc::Receiver<TelemetryRecord>,
    metrics: Arc<PipelineMetrics>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let mut buffer: Vec<TelemetryRecord> = Vec::with_capacity(FLUSH_BATCH_SIZE);
    let mut flush_interval = tokio::time::interval(Duration::from_millis(FLUSH_INTERVAL_MS));

    loop {
        tokio::select! {
            biased;
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    info!("Writer received shutdown — draining channel");
                    // Drain remaining records
                    rx.close();
                    while let Ok(rec) = rx.try_recv() {
                        buffer.push(rec);
                    }
                    if !buffer.is_empty() {
                        match connector.flush_batch(&buffer) {
                            Ok(n) => {
                                metrics.records_flushed.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
                                info!(count = n, "Final drain flush complete");
                            }
                            Err(e) => error!(err = %e, "Final drain flush failed"),
                        }
                    }
                    break;
                }
            }
            Some(record) = rx.recv() => {
                buffer.push(record);
                if buffer.len() >= FLUSH_BATCH_SIZE {
                    match connector.flush_batch(&buffer) {
                        Ok(n) => { metrics.records_flushed.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed); }
                        Err(e) => {
                            error!(err = %e, "Batch flush failed");
                            metrics.errors.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    buffer.clear();
                }
            }
            _ = flush_interval.tick() => {
                if !buffer.is_empty() {
                    match connector.flush_batch(&buffer) {
                        Ok(n) => { metrics.records_flushed.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed); }
                        Err(e) => {
                            error!(err = %e, "Interval flush failed");
                            metrics.errors.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    buffer.clear();
                }
            }
        }
    }
    info!("DuckDB writer task exited cleanly");
}

// ============================================================================
// Filesystem Watcher
// ============================================================================

fn spawn_file_watcher(
    watch_dir: PathBuf,
    tx: mpsc::Sender<TelemetryRecord>,
) -> Result<RecommendedWatcher> {
    let mut watcher = notify::recommended_watcher(move |res: notify::Result<Event>| {
        if let Ok(event) = res {
            if matches!(event.kind, EventKind::Create(_) | EventKind::Modify(_)) {
                for path in &event.paths {
                    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
                    if matches!(ext, "json" | "csv" | "parquet") {
                        info!(path = %path.display(), "File watcher detected new telemetry");
                        let record = TelemetryRecord {
                            event_id: Uuid::new_v4().to_string(),
                            timestamp: Utc::now().to_rfc3339(),
                            source: "file-watcher".to_string(),
                            event_type: format!("file_ingest_{}", ext),
                            severity: "info".to_string(),
                            metric_value: None,
                            metric_unit: None,
                            metadata: serde_json::json!({
                                "file_path": path.to_string_lossy(),
                                "file_size": std::fs::metadata(path).map(|m| m.len()).unwrap_or(0),
                            }),
                        };
                        let _ = tx.try_send(record);
                    }
                }
            }
        }
    })?;

    if watch_dir.exists() {
        watcher.watch(&watch_dir, RecursiveMode::NonRecursive)?;
        info!(dir = %watch_dir.display(), "File watcher active");
    } else {
        warn!(dir = %watch_dir.display(), "Watch directory does not exist — watcher inactive");
    }
    Ok(watcher)
}

// ============================================================================
// Application Entry Point
// ============================================================================

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "nexus_bridge=info".into()),
        )
        .json()
        .init();

    info!(cores = PHYSICAL_CORES, "Nexus-Bridge v1.0.0-beta starting");

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(PHYSICAL_CORES)
        .max_blocking_threads(2)
        .enable_all()
        .thread_name("nexus-worker")
        .build()
        .context("Failed to build Tokio runtime")?;

    runtime.block_on(async {
        // --- Shutdown signal ---
        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        // --- Initialize Data-Lake ---
        let db_path = resolve_db_path();
        let connector = Arc::new(DataLakeConnector::new(&db_path));
        let schema_path = resolve_schema_path();

        if let Err(e) = connector.initialize_schema(&schema_path) {
            warn!(err = %e, "Schema init issue (may need first run with write access)");
        }

        // --- Bounded channel pipeline ---
        let (ingest_tx, ingest_rx) = mpsc::channel::<TelemetryRecord>(CHANNEL_CAPACITY);

        // --- Concurrent state & metrics ---
        let state: Arc<DashMap<String, serde_json::Value>> =
            Arc::new(DashMap::with_capacity(1024));
        let metrics = Arc::new(PipelineMetrics::default());

        // --- Spawn DuckDB writer (single consumer) ---
        let writer_shutdown = shutdown_rx.clone();
        let writer_connector = Arc::clone(&connector);
        let writer_metrics = Arc::clone(&metrics);
        tokio::spawn(async move {
            duckdb_writer_task(writer_connector, ingest_rx, writer_metrics, writer_shutdown).await;
        });

        // --- Spawn file watcher ---
        let watch_dir = resolve_watch_dir();
        let watcher_tx = ingest_tx.clone();
        let _watcher = spawn_file_watcher(watch_dir, watcher_tx);

        // --- Launch secure IPC server ---
        let socket_path = resolve_socket_path();
        let ipc = SecureIpcServer::new(
            socket_path, state, Arc::clone(&metrics), ingest_tx,
        );

        let ipc_shutdown = shutdown_rx.clone();
        let ipc_handle = tokio::spawn(async move {
            if let Err(e) = ipc.serve(ipc_shutdown).await {
                error!(err = %e, "IPC server error");
            }
        });

        info!("All subsystems initialized. Awaiting shutdown signal (Ctrl+C).");

        // --- Graceful shutdown on SIGINT ---
        tokio::signal::ctrl_c().await.expect("Failed to install signal handler");
        info!("SIGINT received — initiating graceful shutdown");

        let _ = shutdown_tx.send(true);

        // Wait for IPC server with timeout
        let _ = tokio::time::timeout(
            Duration::from_secs(SHUTDOWN_DRAIN_TIMEOUT_SEC),
            ipc_handle,
        ).await;

        // Brief pause for writer to drain
        tokio::time::sleep(Duration::from_secs(2)).await;

        let ingested = metrics.records_ingested.load(std::sync::atomic::Ordering::Relaxed);
        let flushed = metrics.records_flushed.load(std::sync::atomic::Ordering::Relaxed);
        let errs = metrics.errors.load(std::sync::atomic::Ordering::Relaxed);
        let rejected = metrics.sanitization_rejections.load(std::sync::atomic::Ordering::Relaxed);

        info!(
            ingested, flushed, errors = errs, rejected,
            "Nexus-Bridge shutdown complete"
        );
        Ok(())
    })
}
