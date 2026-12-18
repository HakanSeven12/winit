//! Wayland drag-and-drop (`wl_data_device`) and `xdg-toplevel-drag-v1` support.
//!
//! Handles two workflows:
//! 1. External file drops (`text/uri-list`) from desktop file managers, mapped to
//!    standard winit `WindowEvent::{HoveredFile, DroppedFile, HoveredFileCancelled}`.
//! 2. Generic drag-and-drop sources and drop targets (with optional SHM drag icon
//!    and `xdg-toplevel-drag-v1` live toplevel attachment), exposed through
//!    `winit::platform::wayland::dnd`.

use std::io::{ErrorKind, Read, Write};
use std::os::unix::ffi::OsStringExt;
use std::os::unix::io::AsRawFd;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::{Mutex, OnceLock};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use ahash::AHashMap;
use tracing::warn;

use sctk::compositor::SurfaceData;
use sctk::data_device_manager::data_device::{DataDevice, DataDeviceHandler};
use sctk::data_device_manager::data_offer::{DataOfferHandler, DragOffer};
use sctk::data_device_manager::data_source::{CopyPasteSource, DataSourceHandler, DragSource};
use sctk::data_device_manager::{DataDeviceManagerState, ReadPipe, WritePipe};
use sctk::globals::GlobalData;
use sctk::reexports::calloop;
use sctk::reexports::client::backend::ObjectId;
use sctk::reexports::client::globals::GlobalList;
use sctk::reexports::client::protocol::wl_data_device::WlDataDevice;
use sctk::reexports::client::protocol::wl_data_device_manager::DndAction;
use sctk::reexports::client::protocol::wl_data_source::WlDataSource;
use sctk::reexports::client::protocol::wl_seat::WlSeat;
use sctk::reexports::client::protocol::wl_shm;
use sctk::reexports::client::protocol::wl_surface::WlSurface;
use sctk::reexports::client::{Connection, Dispatch, Proxy, QueueHandle};
use sctk::reexports::protocols::xdg::shell::client::xdg_toplevel::XdgToplevel;
use sctk::shell::WaylandSurface;
use sctk::shm::slot::{Buffer as ShmBuffer, SlotPool};
use wayland_protocols::xdg::toplevel_drag::v1::client::xdg_toplevel_drag_manager_v1::XdgToplevelDragManagerV1;
use wayland_protocols::xdg::toplevel_drag::v1::client::xdg_toplevel_drag_v1::XdgToplevelDragV1;

use crate::dpi::LogicalPosition;
use crate::event::WindowEvent;
use crate::platform_impl::wayland::state::WinitState;
use crate::platform_impl::wayland::{self, WindowId};

/// MIME type used for standard desktop file drag-and-drop.
const URI_LIST_MIME: &str = "text/uri-list";

/// Maximum bytes read from an external drop offer pipe.
const MAX_OFFER_BYTES: usize = 4 * 1024 * 1024;

/// Maximum bytes read from a Wayland clipboard selection offer pipe (64 MiB).
const MAX_CLIPBOARD_BYTES: usize = 64 * 1024 * 1024;

/// Timeout for reading from a Wayland clipboard selection offer pipe.
const CLIPBOARD_READ_TIMEOUT: Duration = Duration::from_secs(2);

// ── Public API types re-exported via `winit::platform::wayland::dnd` ───────

/// Optional RGBA icon image attached to a Wayland drag when no toplevel window
/// is being moved with the drag.
#[derive(Debug, Clone)]
pub struct DragIcon {
    pub width: u32,
    pub height: u32,
    /// Tightly packed 8-bit straight RGBA pixels (`width * height * 4` bytes).
    pub rgba: Vec<u8>,
}

/// Terminal result of a drag started via [`start_drag`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DragOutcome {
    /// The drag ended in a drop (on an accepting target or placed toplevel).
    Dropped,
    /// The drag was cancelled (e.g. Esc, or dropped where nothing accepted it).
    Cancelled,
}

/// Events produced by generic Wayland drag-and-drop sessions.
#[derive(Debug, Clone)]
pub enum DragEvent {
    /// A drag carrying accepted MIME types entered `window_id` at logical `position`.
    Entered {
        window_id: crate::window::WindowId,
        mime_types: Vec<String>,
        position: LogicalPosition<f64>,
    },
    /// The drag moved inside `window_id` to logical `position`.
    Moved {
        window_id: crate::window::WindowId,
        position: LogicalPosition<f64>,
    },
    /// The drag left `window_id`.
    Left {
        window_id: crate::window::WindowId,
    },
    /// The drag was dropped onto `window_id` at logical `position`.
    Dropped {
        window_id: crate::window::WindowId,
        mime: String,
        data: Vec<u8>,
        position: LogicalPosition<f64>,
    },
    /// The drag identified by `drag_id` (returned by [`start_drag`]) finished.
    Finished {
        drag_id: u64,
        outcome: DragOutcome,
    },
}

/// Commands posted from application/runtime code to the Wayland event loop.
pub(crate) enum DndCommand {
    StartDrag {
        drag_id: u64,
        origin: WindowId,
        mime: String,
        data: Vec<u8>,
        icon: Option<DragIcon>,
        toplevel: Option<(WindowId, i32, i32)>,
    },
    SetAcceptedMimes(Vec<String>),
    ReadClipboard {
        mime_candidates: Vec<String>,
        reply: SyncSender<Result<ClipboardReadReply, ClipboardError>>,
    },
    WriteClipboard {
        entries: Vec<(String, Vec<u8>)>,
        reply: SyncSender<Result<(), ClipboardError>>,
    },
}

pub(crate) enum ClipboardReadReply {
    Empty,
    Immediate(String, Vec<u8>),
    Pipe(String, ReadPipe),
}

struct ActiveClipboardSource {
    source: CopyPasteSource,
    entries: Vec<(String, Vec<u8>)>,
}

/// Async result posted back from a helper pipe-reader thread to the Wayland event loop.
pub(crate) enum DndAsyncResult {
    ExternalFiles {
        window_id: WindowId,
        offer: DragOffer,
        paths: Vec<PathBuf>,
    },
    ExternalGeneric {
        window_id: WindowId,
        offer: DragOffer,
        mime: String,
        data: Vec<u8>,
        position: LogicalPosition<f64>,
    },
}

static EVENTS: OnceLock<Mutex<Vec<DragEvent>>> = OnceLock::new();
static CMD_SENDER: OnceLock<Mutex<Option<calloop::channel::Sender<DndCommand>>>> = OnceLock::new();
static SUPPORTS_TOPLEVEL_DRAG: AtomicBool = AtomicBool::new(false);
static SUPPORTS_DATA_DEVICE: AtomicBool = AtomicBool::new(false);
static EVENT_LOOP_THREAD_ID: OnceLock<Mutex<Option<ThreadId>>> = OnceLock::new();
static NEXT_DRAG_ID: AtomicU64 = AtomicU64::new(1);

/// Errors returned by [`clipboard::read_clipboard`] and [`clipboard::write_clipboard`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClipboardError {
    /// Wayland `wl_data_device_manager` is not available on this connection.
    Unavailable,
    /// No recent input serial (`wl_keyboard`, `wl_pointer`, or `wl_touch`) is available
    /// to authorize `wl_data_device.set_selection`.
    NoSerial,
    /// Reading from or writing to the Wayland selection pipe failed.
    Io(String),
}

impl std::fmt::Display for ClipboardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable => write!(f, "Wayland clipboard is unavailable"),
            Self::NoSerial => write!(f, "no Wayland input serial available for set_selection"),
            Self::Io(msg) => write!(f, "Wayland clipboard I/O error: {msg}"),
        }
    }
}

impl std::error::Error for ClipboardError {}

/// Native Wayland `wl_data_device` clipboard helpers.
pub mod clipboard {
    pub use super::{
        format_uri_list, is_clipboard_available as is_available, read_clipboard,
        select_preferred_mime, write_clipboard, ClipboardError,
    };
}

/// Returns `true` if the Wayland clipboard bridge has an active `wl_data_device_manager`.
pub fn is_clipboard_available() -> bool {
    SUPPORTS_DATA_DEVICE.load(Ordering::Relaxed)
}

/// Picks the first MIME type from `candidates` that appears in `offered`.
pub fn select_preferred_mime(offered: &[String], candidates: &[&str]) -> Option<String> {
    candidates
        .iter()
        .find(|candidate| offered.iter().any(|m| m == *candidate))
        .map(|m| (*m).to_string())
}

/// Formats local filesystem paths as an RFC 2483 `text/uri-list` payload.
pub fn format_uri_list(paths: &[PathBuf]) -> Vec<u8> {
    let mut out = String::new();
    for path in paths {
        let raw = path.to_string_lossy();
        out.push_str("file://");
        for byte in raw.as_bytes() {
            match byte {
                b'A'..=b'Z'
                | b'a'..=b'z'
                | b'0'..=b'9'
                | b'-'
                | b'_'
                | b'.'
                | b'~'
                | b'/' => out.push(*byte as char),
                b => out.push_str(&format!("%{:02X}", b)),
            }
        }
        out.push_str("\r\n");
    }
    out.into_bytes()
}

fn read_pipe_with_timeout(
    mut pipe: ReadPipe,
    max_bytes: usize,
    timeout: Duration,
) -> Result<Option<Vec<u8>>, ClipboardError> {
    let fd = pipe.as_raw_fd();
    // SAFETY: `fd` is an open file descriptor owned by `pipe` for the duration of this function.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 {
        return Err(ClipboardError::Io(std::io::Error::last_os_error().to_string()));
    }
    // SAFETY: `fd` is valid and `flags | libc::O_NONBLOCK` is a valid file status flag mask.
    if unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
        return Err(ClipboardError::Io(std::io::Error::last_os_error().to_string()));
    }

    let deadline = Instant::now() + timeout;
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];

    loop {
        if buf.len() >= max_bytes {
            break;
        }
        match pipe.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                let remaining = max_bytes - buf.len();
                buf.extend_from_slice(&chunk[..n.min(remaining)]);
            },
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) if err.kind() == ErrorKind::WouldBlock => {
                let now = Instant::now();
                if now >= deadline {
                    return Ok(None);
                }
                let rem_ms = deadline
                    .saturating_duration_since(now)
                    .as_millis()
                    .clamp(1, i32::MAX as u128) as i32;
                let mut pfd = libc::pollfd {
                    fd,
                    events: libc::POLLIN,
                    revents: 0,
                };
                // SAFETY: `pfd` points to a valid `libc::pollfd` of length 1 and `fd` is open.
                let rc = unsafe { libc::poll(&mut pfd, 1, rem_ms) };
                if rc == 0 {
                    return Ok(None);
                }
                if rc < 0 {
                    let os_err = std::io::Error::last_os_error();
                    if os_err.kind() == ErrorKind::Interrupted {
                        continue;
                    }
                    return Err(ClipboardError::Io(os_err.to_string()));
                }
            },
            Err(err) => return Err(ClipboardError::Io(err.to_string())),
        }
    }

    Ok(Some(buf))
}

fn is_on_event_loop_thread() -> bool {
    EVENT_LOOP_THREAD_ID
        .get()
        .and_then(|slot| slot.lock().ok())
        .and_then(|guard| *guard)
        .is_some_and(|id| id == std::thread::current().id())
}

fn send_clipboard_command(cmd: DndCommand) -> Result<(), ClipboardError> {
    let slot = CMD_SENDER.get().ok_or(ClipboardError::Unavailable)?;
    let guard = slot.lock().map_err(|_| ClipboardError::Unavailable)?;
    let sender = guard.as_ref().ok_or(ClipboardError::Unavailable)?;
    sender.send(cmd).map_err(|_| ClipboardError::Unavailable)
}

/// Reads the current Wayland selection using the first matching MIME type in `mime_candidates`.
pub fn read_clipboard(
    mime_candidates: &[&str],
) -> Result<Option<(String, Vec<u8>)>, ClipboardError> {
    if !is_clipboard_available() {
        return Err(ClipboardError::Unavailable);
    }
    if is_on_event_loop_thread() {
        return Err(ClipboardError::Io(
            "cannot block Wayland event loop thread".into(),
        ));
    }

    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    send_clipboard_command(DndCommand::ReadClipboard {
        mime_candidates: mime_candidates.iter().map(|s| (*s).to_string()).collect(),
        reply: tx,
    })?;

    match rx.recv_timeout(CLIPBOARD_READ_TIMEOUT) {
        Ok(Ok(ClipboardReadReply::Empty)) => Ok(None),
        Ok(Ok(ClipboardReadReply::Immediate(mime, data))) => Ok(Some((mime, data))),
        Ok(Ok(ClipboardReadReply::Pipe(mime, pipe))) => {
            Ok(read_pipe_with_timeout(pipe, MAX_CLIPBOARD_BYTES, CLIPBOARD_READ_TIMEOUT)?
                .map(|data| (mime, data)))
        },
        Ok(Err(err)) => Err(err),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => Ok(None),
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => Err(ClipboardError::Unavailable),
    }
}

/// Writes `entries` (pairs of `(mime_type, payload)`) to the Wayland selection.
pub fn write_clipboard(entries: Vec<(String, Vec<u8>)>) -> Result<(), ClipboardError> {
    if !is_clipboard_available() {
        return Err(ClipboardError::Unavailable);
    }
    if is_on_event_loop_thread() {
        return Err(ClipboardError::Io(
            "cannot block Wayland event loop thread".into(),
        ));
    }

    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    send_clipboard_command(DndCommand::WriteClipboard { entries, reply: tx })?;

    match rx.recv_timeout(CLIPBOARD_READ_TIMEOUT) {
        Ok(res) => res,
        Err(_) => Err(ClipboardError::Io(
            "timed out waiting for Wayland event loop".into(),
        )),
    }
}

fn events_buf() -> &'static Mutex<Vec<DragEvent>> {
    EVENTS.get_or_init(|| Mutex::new(Vec::new()))
}

fn push_drag_event(event: DragEvent) {
    if let Ok(mut buf) = events_buf().lock() {
        buf.push(event);
    }
}

pub(crate) fn register_command_sender(
    sender: calloop::channel::Sender<DndCommand>,
    supports_toplevel_drag: bool,
    supports_data_device: bool,
) {
    SUPPORTS_TOPLEVEL_DRAG.store(supports_toplevel_drag, Ordering::Relaxed);
    SUPPORTS_DATA_DEVICE.store(supports_data_device, Ordering::Relaxed);
    let thread_slot = EVENT_LOOP_THREAD_ID.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = thread_slot.lock() {
        *guard = Some(std::thread::current().id());
    }
    let slot = CMD_SENDER.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = slot.lock() {
        *guard = Some(sender);
    }
}

/// Returns true if the active Wayland compositor advertised `xdg_toplevel_drag_manager_v1`.
pub fn toplevel_drag_supported() -> bool {
    SUPPORTS_TOPLEVEL_DRAG.load(Ordering::Relaxed)
}

/// Configures additional MIME types accepted by drop targets beyond active in-process
/// drags and `text/uri-list`.
pub fn set_accepted_mimes(mimes: Vec<String>) {
    if let Some(slot) = CMD_SENDER.get() {
        if let Ok(guard) = slot.lock() {
            if let Some(sender) = guard.as_ref() {
                let _ = sender.send(DndCommand::SetAcceptedMimes(mimes));
            }
        }
    }
}

/// Starts a Wayland `wl_data_device.start_drag` session originating from `origin`.
///
/// If `toplevel` is `Some((window_id, offset_x, offset_y))` and the compositor
/// supports `xdg-toplevel-drag-v1`, that window's `xdg_toplevel` is attached to
/// the drag before `start_drag` is issued.
///
/// Returns `Some(drag_id)` if queued onto the active Wayland event loop, or `None`
/// if Wayland DnD is unavailable. A matching [`DragEvent::Finished`] event will be
/// emitted once the drag completes or is cancelled.
pub fn start_drag(
    origin: crate::window::WindowId,
    mime: String,
    data: Vec<u8>,
    icon: Option<DragIcon>,
    toplevel: Option<(crate::window::WindowId, i32, i32)>,
) -> Option<u64> {
    let slot = CMD_SENDER.get()?;
    let guard = slot.lock().ok()?;
    let sender = guard.as_ref()?;
    let drag_id = NEXT_DRAG_ID.fetch_add(1, Ordering::Relaxed);
    let toplevel = toplevel.map(|(wid, ox, oy)| (wid.0, ox, oy));
    sender
        .send(DndCommand::StartDrag {
            drag_id,
            origin: origin.0,
            mime,
            data,
            icon,
            toplevel,
        })
        .ok()?;
    Some(drag_id)
}

/// Drains all queued generic Wayland drag-and-drop events.
pub fn drain_events() -> Vec<DragEvent> {
    let Ok(mut buf) = events_buf().lock() else {
        return Vec::new();
    };
    std::mem::take(&mut *buf)
}

// ── Per-WinitState Wayland DnD state ───────────────────────────────────────

#[derive(Debug)]
enum ActiveOfferKind {
    ExternalFiles {
        window_id: WindowId,
    },
    Generic {
        window_id: WindowId,
        mime: String,
        in_process: bool,
        position: LogicalPosition<f64>,
    },
}

struct IconResources {
    surface: WlSurface,
    _buffer: ShmBuffer,
    _pool: SlotPool,
}

impl Drop for IconResources {
    fn drop(&mut self) {
        self.surface.destroy();
    }
}

struct ActiveDragSource {
    drag_id: u64,
    source: DragSource,
    mime: String,
    data: Vec<u8>,
    toplevel_drag: Option<XdgToplevelDragV1>,
    toplevel_attached: bool,
    _icon: Option<IconResources>,
    dropped: bool,
    finished_emitted: bool,
}

pub(crate) struct DndState {
    pub(crate) manager: Option<DataDeviceManagerState>,
    pub(crate) toplevel_drag_manager: Option<XdgToplevelDragManagerV1>,
    pub(crate) data_devices: AHashMap<ObjectId, DataDevice>,
    accepted_mimes: Vec<String>,
    active_offer: Option<ActiveOfferKind>,
    active_source: Option<ActiveDragSource>,
    active_clipboard_source: Option<ActiveClipboardSource>,
    pub(crate) last_pointer_press_serial: Option<(WlSeat, u32)>,
    pub(crate) last_input_serial: Option<(WlSeat, u32)>,
    pub(crate) focused_seat: Option<WlSeat>,
    pub(crate) async_result_tx: Option<calloop::channel::Sender<DndAsyncResult>>,
    pub(crate) awakener: Option<calloop::ping::Ping>,
}

impl DndState {
    pub(crate) fn new(globals: &GlobalList, qh: &QueueHandle<WinitState>) -> Self {
        let manager = DataDeviceManagerState::bind(globals, qh).ok();
        let toplevel_drag_manager = globals
            .bind::<XdgToplevelDragManagerV1, _, _>(qh, 1..=1, GlobalData)
            .ok();
        Self {
            manager,
            toplevel_drag_manager,
            data_devices: AHashMap::default(),
            accepted_mimes: Vec::new(),
            active_offer: None,
            active_source: None,
            active_clipboard_source: None,
            last_pointer_press_serial: None,
            last_input_serial: None,
            focused_seat: None,
            async_result_tx: None,
            awakener: None,
        }
    }

    pub(crate) fn record_input_serial(&mut self, seat: &WlSeat, serial: u32) {
        self.last_input_serial = Some((seat.clone(), serial));
    }

    pub(crate) fn supports_toplevel_drag(&self) -> bool {
        self.toplevel_drag_manager.is_some()
    }

    pub(crate) fn ensure_seat_device(&mut self, seat: &WlSeat, qh: &QueueHandle<WinitState>) {
        if let Some(manager) = &self.manager {
            let id = seat.id();
            self.data_devices
                .entry(id)
                .or_insert_with(|| manager.get_data_device(qh, seat));
        }
    }

    pub(crate) fn remove_seat_device(&mut self, seat: &WlSeat) {
        self.data_devices.remove(&seat.id());
        if let Some((last_seat, _)) = &self.last_pointer_press_serial {
            if last_seat.id() == seat.id() {
                self.last_pointer_press_serial = None;
            }
        }
        if let Some((last_seat, _)) = &self.last_input_serial {
            if last_seat.id() == seat.id() {
                self.last_input_serial = None;
            }
        }
        if self
            .focused_seat
            .as_ref()
            .is_some_and(|focused| focused.id() == seat.id())
        {
            self.focused_seat = None;
        }
    }

    fn emit_event(&self, event: DragEvent) {
        push_drag_event(event);
        if let Some(awakener) = &self.awakener {
            awakener.ping();
        }
    }

    fn finish_active_source(&mut self, outcome: DragOutcome) {
        if let Some(mut active) = self.active_source.take() {
            // Protocol requirement: destroy xdg_toplevel_drag_v1 BEFORE wl_data_source,
            // and only after dnd_drop_performed or cancelled.
            if let Some(td) = active.toplevel_drag.take() {
                td.destroy();
            }
            active.source.inner().destroy();
            if !active.finished_emitted {
                active.finished_emitted = true;
                self.emit_event(DragEvent::Finished {
                    drag_id: active.drag_id,
                    outcome,
                });
            }
        }
    }
}

impl WinitState {
    pub(crate) fn handle_dnd_command(
        &mut self,
        cmd: DndCommand,
        qh: &QueueHandle<Self>,
        conn: &Connection,
    ) {
        match cmd {
            DndCommand::SetAcceptedMimes(mimes) => {
                self.dnd_state.accepted_mimes = mimes;
            },
            DndCommand::StartDrag {
                drag_id,
                origin,
                mime,
                data,
                icon,
                toplevel,
            } => {
                self.start_wayland_drag(drag_id, origin, mime, data, icon, toplevel, qh, conn);
            },
            DndCommand::ReadClipboard {
                mime_candidates,
                reply,
            } => {
                self.handle_read_clipboard(mime_candidates, reply, conn);
            },
            DndCommand::WriteClipboard { entries, reply } => {
                self.handle_write_clipboard(entries, reply, qh, conn);
            },
        }
    }

    fn handle_read_clipboard(
        &self,
        mime_candidates: Vec<String>,
        reply: SyncSender<Result<ClipboardReadReply, ClipboardError>>,
        conn: &Connection,
    ) {
        if let Some(active) = &self.dnd_state.active_clipboard_source {
            for candidate in &mime_candidates {
                if let Some((mime, data)) = active.entries.iter().find(|(m, _)| m == candidate) {
                    let _ = reply.send(Ok(ClipboardReadReply::Immediate(
                        mime.clone(),
                        data.clone(),
                    )));
                    return;
                }
            }
            let _ = reply.send(Ok(ClipboardReadReply::Empty));
            return;
        }

        let offer = self
            .dnd_state
            .focused_seat
            .as_ref()
            .and_then(|seat| self.dnd_state.data_devices.get(&seat.id()))
            .and_then(|device| device.data().selection_offer())
            .or_else(|| {
                self.dnd_state
                    .data_devices
                    .values()
                    .find_map(|device| device.data().selection_offer())
            });

        let Some(offer) = offer else {
            let _ = reply.send(Ok(ClipboardReadReply::Empty));
            return;
        };

        let candidate_refs: Vec<&str> = mime_candidates.iter().map(String::as_str).collect();
        let chosen_mime =
            offer.with_mime_types(|offered| select_preferred_mime(offered, &candidate_refs));
        let Some(mime) = chosen_mime else {
            let _ = reply.send(Ok(ClipboardReadReply::Empty));
            return;
        };

        match offer.receive(mime.clone()) {
            Ok(pipe) => {
                let _ = conn.flush();
                let _ = reply.send(Ok(ClipboardReadReply::Pipe(mime, pipe)));
            },
            Err(err) => {
                let _ = reply.send(Err(ClipboardError::Io(format!("{err:?}"))));
            },
        }
    }

    fn handle_write_clipboard(
        &mut self,
        entries: Vec<(String, Vec<u8>)>,
        reply: SyncSender<Result<(), ClipboardError>>,
        qh: &QueueHandle<Self>,
        conn: &Connection,
    ) {
        let Some(focused) = self.dnd_state.focused_seat.clone() else {
            let _ = reply.send(Err(ClipboardError::NoSerial));
            return;
        };
        let Some((seat, serial)) = self
            .dnd_state
            .last_input_serial
            .clone()
            .filter(|(s, _)| s.id() == focused.id())
        else {
            let _ = reply.send(Err(ClipboardError::NoSerial));
            return;
        };

        self.dnd_state.ensure_seat_device(&seat, qh);
        let Some(manager) = self.dnd_state.manager.as_ref() else {
            let _ = reply.send(Err(ClipboardError::Unavailable));
            return;
        };
        let Some(device) = self.dnd_state.data_devices.get(&seat.id()) else {
            let _ = reply.send(Err(ClipboardError::Unavailable));
            return;
        };

        if let Some(prev) = self.dnd_state.active_clipboard_source.take() {
            prev.source.inner().destroy();
        }

        if entries.is_empty() {
            device.unset_selection(serial);
            let _ = conn.flush();
            let _ = reply.send(Ok(()));
            return;
        }

        let source =
            manager.create_copy_paste_source(qh, entries.iter().map(|(m, _)| m.as_str()));
        source.set_selection(device, serial);
        let _ = conn.flush();
        self.dnd_state.active_clipboard_source = Some(ActiveClipboardSource { source, entries });
        let _ = reply.send(Ok(()));
    }

    #[allow(clippy::too_many_arguments)]
    fn start_wayland_drag(
        &mut self,
        drag_id: u64,
        origin: WindowId,
        mime: String,
        data: Vec<u8>,
        icon: Option<DragIcon>,
        toplevel: Option<(WindowId, i32, i32)>,
        qh: &QueueHandle<Self>,
        conn: &Connection,
    ) {
        if self.dnd_state.active_source.is_some() {
            self.dnd_state.finish_active_source(DragOutcome::Cancelled);
        }

        let Some((seat, serial)) = self.dnd_state.last_pointer_press_serial.clone() else {
            warn!("Wayland drag requested without an active pointer press serial");
            self.dnd_state.emit_event(DragEvent::Finished {
                drag_id,
                outcome: DragOutcome::Cancelled,
            });
            self.dispatched_events = true;
            return;
        };

        self.dnd_state.ensure_seat_device(&seat, qh);
        let Some(manager) = &self.dnd_state.manager else {
            self.dnd_state.emit_event(DragEvent::Finished {
                drag_id,
                outcome: DragOutcome::Cancelled,
            });
            self.dispatched_events = true;
            return;
        };
        let Some(device) = self.dnd_state.data_devices.get(&seat.id()) else {
            self.dnd_state.emit_event(DragEvent::Finished {
                drag_id,
                outcome: DragOutcome::Cancelled,
            });
            self.dispatched_events = true;
            return;
        };

        let origin_wl_surface = self
            .windows
            .borrow()
            .get(&origin)
            .map(|w| w.lock().unwrap().window.wl_surface().clone());
        let Some(origin_wl_surface) = origin_wl_surface else {
            warn!("Wayland drag origin window not found");
            self.dnd_state.emit_event(DragEvent::Finished {
                drag_id,
                outcome: DragOutcome::Cancelled,
            });
            self.dispatched_events = true;
            return;
        };

        let source = manager.create_drag_and_drop_source(
            qh,
            [mime.as_str()],
            DndAction::Move | DndAction::Copy,
        );

        // Per xdg-toplevel-drag-v1 spec: get_xdg_toplevel_drag MUST be issued BEFORE start_drag,
        // and attaching an existing/unmapped toplevel before start_drag moves it immediately.
        let mut toplevel_drag = None;
        let mut toplevel_attached = false;
        if let Some((target_wid, ox, oy)) = toplevel {
            if let Some(tdm) = self.dnd_state.toplevel_drag_manager.as_ref() {
                let target_toplevel: Option<XdgToplevel> = self
                    .windows
                    .borrow()
                    .get(&target_wid)
                    .map(|w| w.lock().unwrap().window.xdg_toplevel().clone());
                if let Some(target_toplevel) = target_toplevel {
                    let td = tdm.get_xdg_toplevel_drag(source.inner(), qh, ());
                    td.attach(&target_toplevel, ox, oy);
                    toplevel_drag = Some(td);
                    toplevel_attached = true;
                }
            }
        }

        // Only create a drag icon surface when no live toplevel window is attached.
        let icon_res = if !toplevel_attached {
            icon.and_then(|img| self.create_drag_icon_surface(&img, qh))
        } else {
            None
        };
        let icon_surface = icon_res.as_ref().map(|r| &r.surface);

        source.start_drag(device, &origin_wl_surface, icon_surface, serial);

        self.dnd_state.active_source = Some(ActiveDragSource {
            drag_id,
            source,
            mime,
            data,
            toplevel_drag,
            toplevel_attached,
            _icon: icon_res,
            dropped: false,
            finished_emitted: false,
        });

        let _ = conn.flush();
    }

    fn create_drag_icon_surface(
        &self,
        icon: &DragIcon,
        qh: &QueueHandle<Self>,
    ) -> Option<IconResources> {
        let width = icon.width;
        let height = icon.height;
        if width == 0 || height == 0 {
            return None;
        }
        let expected = (width as usize).checked_mul(height as usize)?.checked_mul(4)?;
        if icon.rgba.len() != expected {
            return None;
        }
        let mut pool = SlotPool::new(expected, &self.shm).ok()?;
        let (buffer, canvas) = pool
            .create_buffer(
                width as i32,
                height as i32,
                (width * 4) as i32,
                wl_shm::Format::Argb8888,
            )
            .ok()?;
        rgba_to_premultiplied_argb8888(&icon.rgba, canvas);
        let surface = self.compositor_state.create_surface(qh);
        buffer.attach_to(&surface).ok()?;
        surface.damage_buffer(0, 0, width as i32, height as i32);
        surface.commit();
        Some(IconResources {
            surface,
            _buffer: buffer,
            _pool: pool,
        })
    }

    pub(crate) fn handle_dnd_async_result(&mut self, result: DndAsyncResult, conn: &Connection) {
        match result {
            DndAsyncResult::ExternalFiles {
                window_id,
                offer,
                paths,
            } => {
                if self.windows.borrow().contains_key(&window_id) {
                    for path in paths {
                        self.events_sink
                            .push_window_event(WindowEvent::DroppedFile(path), window_id);
                    }
                    self.dispatched_events = true;
                }
                offer.finish();
                offer.destroy();
                let _ = conn.flush();
            },
            DndAsyncResult::ExternalGeneric {
                window_id,
                offer,
                mime,
                data,
                position,
            } => {
                if self.windows.borrow().contains_key(&window_id) {
                    self.dnd_state.emit_event(DragEvent::Dropped {
                        window_id: crate::window::WindowId(window_id),
                        mime,
                        data,
                        position,
                    });
                    self.dispatched_events = true;
                }
                offer.finish();
                offer.destroy();
                let _ = conn.flush();
            },
        }
    }
}

// ── SCTK DataDeviceHandler / DataOfferHandler / DataSourceHandler ──────────

impl DataDeviceHandler for WinitState {
    fn enter(
        &mut self,
        conn: &Connection,
        _qh: &QueueHandle<Self>,
        data_device: &WlDataDevice,
        x: f64,
        y: f64,
        wl_surface: &WlSurface,
    ) {
        let Some(device) = self
            .dnd_state
            .data_devices
            .values()
            .find(|d| d.inner().id() == data_device.id())
        else {
            return;
        };
        let Some(offer) = device.data().drag_offer() else {
            return;
        };

        let parent_surface = wl_surface
            .data::<SurfaceData>()
            .and_then(|data| data.parent_surface())
            .unwrap_or(wl_surface);
        let window_id = wayland::make_wid(parent_surface);
        if !self.windows.borrow().contains_key(&window_id) {
            return;
        }

        let active_mime = self
            .dnd_state
            .active_source
            .as_ref()
            .map(|s| s.mime.clone());
        let accepted_mimes = &self.dnd_state.accepted_mimes;

        enum MatchKind {
            Generic {
                mime: String,
                all_mimes: Vec<String>,
                in_process: bool,
            },
            ExternalFiles,
        }

        let matched = offer.with_mime_types(|mimes| {
            // Prefer an active in-process drag MIME first.
            if let Some(ref own_mime) = active_mime {
                if mimes.iter().any(|m| m == own_mime) {
                    return Some(MatchKind::Generic {
                        mime: own_mime.clone(),
                        all_mimes: mimes.to_vec(),
                        in_process: true,
                    });
                }
            }
            // Next, check any app-configured generic accepted MIME types.
            if let Some(m) = mimes
                .iter()
                .find(|m| accepted_mimes.iter().any(|acc| acc == *m))
            {
                return Some(MatchKind::Generic {
                    mime: m.clone(),
                    all_mimes: mimes.to_vec(),
                    in_process: false,
                });
            }
            // Finally, standard file manager drops.
            if mimes.iter().any(|m| m == URI_LIST_MIME) {
                return Some(MatchKind::ExternalFiles);
            }
            None
        });

        match matched {
            Some(MatchKind::Generic {
                mime,
                all_mimes,
                in_process,
            }) => {
                offer.accept_mime_type(offer.serial, Some(mime.clone()));
                offer.set_actions(DndAction::Move | DndAction::Copy, DndAction::Move);
                let position = LogicalPosition::new(x, y);
                self.dnd_state.active_offer = Some(ActiveOfferKind::Generic {
                    window_id,
                    mime,
                    in_process,
                    position,
                });
                self.dnd_state.emit_event(DragEvent::Entered {
                    window_id: crate::window::WindowId(window_id),
                    mime_types: all_mimes,
                    position,
                });
                self.dispatched_events = true;
            },
            Some(MatchKind::ExternalFiles) => {
                offer.accept_mime_type(offer.serial, Some(URI_LIST_MIME.to_string()));
                offer.set_actions(DndAction::Copy, DndAction::Copy);
                self.dnd_state.active_offer = Some(ActiveOfferKind::ExternalFiles { window_id });
                self.events_sink
                    .push_window_event(WindowEvent::HoveredFile(PathBuf::new()), window_id);
                self.dispatched_events = true;
            },
            None => {
                offer.accept_mime_type(offer.serial, None);
                offer.set_actions(DndAction::None, DndAction::None);
                self.dnd_state.active_offer = None;
            },
        }
        let _ = conn.flush();
    }

    fn leave(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, _data_device: &WlDataDevice) {
        match self.dnd_state.active_offer.take() {
            Some(ActiveOfferKind::ExternalFiles { window_id }) => {
                self.events_sink
                    .push_window_event(WindowEvent::HoveredFileCancelled, window_id);
                self.dispatched_events = true;
            },
            Some(ActiveOfferKind::Generic { window_id, .. }) => {
                self.dnd_state.emit_event(DragEvent::Left {
                    window_id: crate::window::WindowId(window_id),
                });
                self.dispatched_events = true;
            },
            None => {},
        }
    }

    fn motion(
        &mut self,
        conn: &Connection,
        _qh: &QueueHandle<Self>,
        data_device: &WlDataDevice,
        x: f64,
        y: f64,
    ) {
        match self.dnd_state.active_offer.as_mut() {
            Some(ActiveOfferKind::Generic {
                window_id,
                mime,
                position,
                ..
            }) => {
                let wid = *window_id;
                let mime = mime.clone();
                let pos = LogicalPosition::new(x, y);
                *position = pos;
                if let Some(device) = self
                    .dnd_state
                    .data_devices
                    .values()
                    .find(|d| d.inner().id() == data_device.id())
                {
                    if let Some(offer) = device.data().drag_offer() {
                        offer.accept_mime_type(offer.serial, Some(mime));
                        offer.set_actions(DndAction::Move | DndAction::Copy, DndAction::Move);
                    }
                }
                self.dnd_state.emit_event(DragEvent::Moved {
                    window_id: crate::window::WindowId(wid),
                    position: pos,
                });
                self.dispatched_events = true;
                let _ = conn.flush();
            },
            Some(ActiveOfferKind::ExternalFiles { .. }) => {
                if let Some(device) = self
                    .dnd_state
                    .data_devices
                    .values()
                    .find(|d| d.inner().id() == data_device.id())
                {
                    if let Some(offer) = device.data().drag_offer() {
                        offer.accept_mime_type(offer.serial, Some(URI_LIST_MIME.to_string()));
                        offer.set_actions(DndAction::Copy, DndAction::Copy);
                    }
                }
                let _ = conn.flush();
            },
            None => {},
        }
    }

    fn selection(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        data_device: &WlDataDevice,
    ) {
        let Some(device) = self
            .dnd_state
            .data_devices
            .values()
            .find(|d| d.inner().id() == data_device.id())
        else {
            return;
        };

        if let Some(active) = &self.dnd_state.active_clipboard_source {
            let matches_owned = device.data().selection_offer().is_some_and(|offer| {
                offer.with_mime_types(|offered| {
                    active
                        .entries
                        .iter()
                        .all(|(m, _)| offered.iter().any(|o| o == m))
                })
            });
            if !matches_owned {
                if let Some(prev) = self.dnd_state.active_clipboard_source.take() {
                    prev.source.inner().destroy();
                }
            }
        }
    }

    fn drop_performed(
        &mut self,
        conn: &Connection,
        _qh: &QueueHandle<Self>,
        data_device: &WlDataDevice,
    ) {
        let Some(active_offer) = self.dnd_state.active_offer.take() else {
            return;
        };
        let Some(device) = self
            .dnd_state
            .data_devices
            .values()
            .find(|d| d.inner().id() == data_device.id())
        else {
            return;
        };
        let Some(offer) = device.data().drag_offer() else {
            return;
        };

        match active_offer {
            ActiveOfferKind::Generic {
                window_id,
                mime,
                in_process: true,
                position,
            } => {
                let data = self
                    .dnd_state
                    .active_source
                    .as_mut()
                    .map(|src| {
                        src.dropped = true;
                        src.data.clone()
                    })
                    .unwrap_or_default();
                offer.finish();
                offer.destroy();
                let _ = conn.flush();
                self.dnd_state.emit_event(DragEvent::Dropped {
                    window_id: crate::window::WindowId(window_id),
                    mime,
                    data,
                    position,
                });
                self.dispatched_events = true;
            },
            ActiveOfferKind::Generic {
                window_id,
                mime,
                in_process: false,
                position,
            } => {
                let Ok(mut pipe) = offer.receive(mime.clone()) else {
                    offer.destroy();
                    let _ = conn.flush();
                    return;
                };
                let _ = conn.flush();
                let Some(tx) = self.dnd_state.async_result_tx.clone() else {
                    offer.destroy();
                    return;
                };
                std::thread::Builder::new()
                    .name("winit-wayland-dnd-read".to_string())
                    .spawn(move || {
                        let mut data = Vec::new();
                        let mut limited = (&mut pipe).take(MAX_OFFER_BYTES as u64);
                        let _ = limited.read_to_end(&mut data);
                        let _ = tx.send(DndAsyncResult::ExternalGeneric {
                            window_id,
                            offer,
                            mime,
                            data,
                            position,
                        });
                    })
                    .ok();
            },
            ActiveOfferKind::ExternalFiles { window_id } => {
                let Ok(mut pipe) = offer.receive(URI_LIST_MIME.to_string()) else {
                    offer.destroy();
                    let _ = conn.flush();
                    return;
                };
                // Flush wl_data_offer.receive before reading on the helper thread.
                let _ = conn.flush();
                let Some(tx) = self.dnd_state.async_result_tx.clone() else {
                    offer.destroy();
                    return;
                };
                std::thread::Builder::new()
                    .name("winit-wayland-dnd-read".to_string())
                    .spawn(move || {
                        let mut bytes = Vec::new();
                        let mut limited = (&mut pipe).take(MAX_OFFER_BYTES as u64);
                        let _ = limited.read_to_end(&mut bytes);
                        let paths = parse_uri_list_bytes(&bytes);
                        let _ = tx.send(DndAsyncResult::ExternalFiles {
                            window_id,
                            offer,
                            paths,
                        });
                    })
                    .ok();
            },
        }
    }
}

impl DataOfferHandler for WinitState {
    fn source_actions(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _offer: &mut DragOffer,
        _actions: DndAction,
    ) {
    }

    fn selected_action(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _offer: &mut DragOffer,
        _actions: DndAction,
    ) {
    }
}

impl DataSourceHandler for WinitState {
    fn accept_mime(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _source: &WlDataSource,
        _mime: Option<String>,
    ) {
    }

    fn send_request(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        source: &WlDataSource,
        mime: String,
        mut fd: WritePipe,
    ) {
        if let Some(active) = self.dnd_state.active_source.as_ref() {
            if active.source.inner().id() == source.id() && active.mime == mime {
                let payload = active.data.clone();
                let _ = std::thread::Builder::new()
                    .name("winit-wayland-dnd-write".to_string())
                    .spawn(move || {
                        let _ = fd.write_all(&payload);
                    });
                return;
            }
        }

        if let Some(active) = self.dnd_state.active_clipboard_source.as_ref() {
            if active.source.inner().id() == source.id() {
                if let Some((_, payload)) = active.entries.iter().find(|(m, _)| *m == mime) {
                    let payload = payload.clone();
                    let _ = std::thread::Builder::new()
                        .name("winit-wayland-clip-write".to_string())
                        .spawn(move || {
                            let _ = fd.write_all(&payload);
                        });
                }
            }
        }
    }

    fn cancelled(
        &mut self,
        conn: &Connection,
        _qh: &QueueHandle<Self>,
        source: &WlDataSource,
    ) {
        if self
            .dnd_state
            .active_source
            .as_ref()
            .is_some_and(|s| s.source.inner().id() == source.id())
        {
            self.dnd_state.finish_active_source(DragOutcome::Cancelled);
            self.dispatched_events = true;
            let _ = conn.flush();
            return;
        }

        if self
            .dnd_state
            .active_clipboard_source
            .as_ref()
            .is_some_and(|s| s.source.inner().id() == source.id())
        {
            if let Some(active) = self.dnd_state.active_clipboard_source.take() {
                active.source.inner().destroy();
            }
            let _ = conn.flush();
        }
    }

    fn dnd_dropped(
        &mut self,
        conn: &Connection,
        _qh: &QueueHandle<Self>,
        source: &WlDataSource,
    ) {
        if let Some(active) = self.dnd_state.active_source.as_mut() {
            if active.source.inner().id() == source.id() {
                // Spec allows destroying xdg_toplevel_drag_v1 once dnd_drop_performed arrives.
                if let Some(td) = active.toplevel_drag.take() {
                    td.destroy();
                }
                if !active.dropped && !active.finished_emitted {
                    // Toplevel drag dropped outside any accepting drop target (placed on desktop).
                    active.finished_emitted = true;
                    let drag_id = active.drag_id;
                    let outcome = if active.toplevel_attached {
                        DragOutcome::Dropped
                    } else {
                        DragOutcome::Cancelled
                    };
                    self.dnd_state.emit_event(DragEvent::Finished { drag_id, outcome });
                    self.dispatched_events = true;
                }
                let _ = conn.flush();
            }
        }
    }

    fn dnd_finished(
        &mut self,
        conn: &Connection,
        _qh: &QueueHandle<Self>,
        source: &WlDataSource,
    ) {
        if self
            .dnd_state
            .active_source
            .as_ref()
            .is_some_and(|s| s.source.inner().id() == source.id())
        {
            self.dnd_state.finish_active_source(DragOutcome::Dropped);
            self.dispatched_events = true;
            let _ = conn.flush();
        }
    }

    fn action(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _source: &WlDataSource,
        _action: DndAction,
    ) {
    }
}

impl Dispatch<XdgToplevelDragManagerV1, GlobalData> for WinitState {
    fn event(
        _state: &mut Self,
        _proxy: &XdgToplevelDragManagerV1,
        _event: <XdgToplevelDragManagerV1 as Proxy>::Event,
        _data: &GlobalData,
        _conn: &Connection,
        _qhandle: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<XdgToplevelDragV1, ()> for WinitState {
    fn event(
        _state: &mut Self,
        _proxy: &XdgToplevelDragV1,
        _event: <XdgToplevelDragV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qhandle: &QueueHandle<Self>,
    ) {
    }
}

sctk::delegate_data_device!(WinitState);

// ── Pixel & URI helpers ────────────────────────────────────────────────────

/// Converts straight RGBA8888 pixels into little-endian premultiplied ARGB8888 (`[B, G, R, A]`)
/// as required by `wl_shm::Format::Argb8888`.
fn rgba_to_premultiplied_argb8888(rgba: &[u8], dst: &mut [u8]) {
    for (src_px, dst_px) in rgba.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
        let a = u16::from(src_px[3]);
        let r = ((u16::from(src_px[0]) * a + 127) / 255) as u8;
        let g = ((u16::from(src_px[1]) * a + 127) / 255) as u8;
        let b = ((u16::from(src_px[2]) * a + 127) / 255) as u8;
        dst_px[0] = b;
        dst_px[1] = g;
        dst_px[2] = r;
        dst_px[3] = src_px[3];
    }
}

/// Parses an RFC 2483 `text/uri-list` payload into local filesystem paths.
pub fn parse_uri_list_bytes(raw: &[u8]) -> Vec<PathBuf> {
    let text = String::from_utf8_lossy(raw);
    let mut paths = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let encoded_path = if let Some(rest) = line.strip_prefix("file://localhost/") {
            format!("/{rest}")
        } else if let Some(rest) = line.strip_prefix("file:///") {
            format!("/{rest}")
        } else if let Some(rest) = line.strip_prefix("file:/") {
            if rest.starts_with('/') {
                continue;
            }
            format!("/{rest}")
        } else {
            continue;
        };
        let decoded: Vec<u8> = percent_encoding::percent_decode_str(&encoded_path).collect();
        if !decoded.is_empty() {
            paths.push(PathBuf::from(std::ffi::OsString::from_vec(decoded)));
        }
    }
    paths
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_standard_uri_list() {
        let raw = b"# comment\r\nfile:///home/user/My%20Drawing.dwg\r\nfile://localhost/tmp/%C3%A7izim%201.dxf\n\nhttps://example.com/ignored.dwg\n";
        let paths = parse_uri_list_bytes(raw);
        assert_eq!(
            paths,
            vec![
                PathBuf::from("/home/user/My Drawing.dwg"),
                PathBuf::from("/tmp/çizim 1.dxf"),
            ]
        );
    }

    #[test]
    fn ignores_remote_file_hosts() {
        let raw = b"file://remotehost/share/plan.dwg\nfile:///local/plan.dwg\n";
        let paths = parse_uri_list_bytes(raw);
        assert_eq!(paths, vec![PathBuf::from("/local/plan.dwg")]);
    }

    #[test]
    fn premultiplies_rgba_to_argb8888() {
        let rgba = [255, 100, 0, 128];
        let mut out = [0u8; 4];
        rgba_to_premultiplied_argb8888(&rgba, &mut out);
        // Little-endian ARGB8888 = [B, G, R, A]
        assert_eq!(out, [0, 50, 128, 128]);
    }

    #[test]
    fn selects_preferred_mime_in_candidate_order() {
        let offered = vec![
            "text/html".to_string(),
            "text/plain;charset=utf-8".to_string(),
            "UTF8_STRING".to_string(),
        ];
        assert_eq!(
            select_preferred_mime(&offered, &["text/plain;charset=utf-8", "text/plain"]),
            Some("text/plain;charset=utf-8".to_string())
        );
        assert_eq!(
            select_preferred_mime(&offered, &["image/png", "UTF8_STRING", "text/html"]),
            Some("UTF8_STRING".to_string())
        );
        assert_eq!(select_preferred_mime(&offered, &["image/png"]), None);
    }

    #[test]
    fn formats_uri_list_with_percent_encoding() {
        let paths = vec![
            PathBuf::from("/home/user/My Drawing.dwg"),
            PathBuf::from("/tmp/çizim.dxf"),
        ];
        let encoded = String::from_utf8(format_uri_list(&paths)).unwrap();
        assert_eq!(
            encoded,
            "file:///home/user/My%20Drawing.dwg\r\nfile:///tmp/%C3%A7izim.dxf\r\n"
        );
    }
}
