//! Service family: net_media (ws2_32, winhttp, crypt32, mfplat, mfreadwrite).
//! See services/mod.rs for conventions.
//!
//! Policy: the title runs fully offline. Networking APIs initialise, but nothing
//! ever opens a real connection: every attempt to reach another machine fails
//! promptly with "network unreachable" / "host not found" so the game takes its
//! offline paths. This file performs no host socket or DNS operation whatsoever.
//!
//! Adapted in spirit from the reference loader's `victory-hle/src/modules/net.rs`
//! (GPL-3.0-or-later): error codes WSAENETUNREACH (10051), WSAHOST_NOT_FOUND
//! (11001), ERROR_WINHTTP_CANNOT_CONNECT (12029), and the observation that proxy
//! auto-detection must fail/say "no proxy" (it uses ERROR_WINHTTP_AUTODETECTION_FAILED
//! 12180 for GetProxyForUrl; here GetProxyForUrl reports "no proxy" as specified).
//! Deliberate difference: the reference lets loopback through and rejects only
//! WinHttpConnect to non-loopback hosts; here loopback is unreachable too and
//! WinHttpConnect hands out a handle whose SendRequest fails.
//!
//! Winsock ordinals were taken from the export table of Wine's x86_64
//! ws2_32.dll (CrossOver install) and cross-checked against the standard
//! ordinal list; the mingw-w64 import library does not carry ordinals.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use crate::registry::Registry;
use crate::util::{write_cstr, write_wstr, wstr};
use crate::{cpu, teb};

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn stub_once(name: &'static str, why: &str) {
    static SEEN: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let mut s = lock(&SEEN);
    if !s.contains(&name) {
        s.push(name);
        eprintln!("[xhost] STUB {name}: {why}");
    }
}

// ---------------------------------------------------------------------------
// Winsock
// ---------------------------------------------------------------------------

const INVALID_SOCKET: u64 = u64::MAX;
const SOCKET_ERROR: i32 = -1;

const WSAEINTR: u32 = 10004;
const WSAEFAULT: u32 = 10014;
const WSAEINVAL: u32 = 10022;
const WSAEWOULDBLOCK: u32 = 10035;
const WSAENOTSOCK: u32 = 10038;
const WSAESOCKTNOSUPPORT: u32 = 10044;
const WSAEOPNOTSUPP: u32 = 10045;
const WSAEAFNOSUPPORT: u32 = 10047;
const WSAENETUNREACH: u32 = 10051;
const WSAENOTCONN: u32 = 10057;
const WSAVERNOTSUPPORTED: u32 = 10092;
const WSANOTINITIALISED: u32 = 10093;
const WSAHOST_NOT_FOUND: u32 = 11001;
const WSANO_DATA: u32 = 11004;

const AF_INET: i32 = 2;
const AF_INET6: i32 = 23;
const SOL_SOCKET: i32 = 0xffff;
const FIONBIO: u32 = 0x8004_667E;
const SIO_GET_EXTENSION_FUNCTION_POINTER: u32 = 0xC800_0006;

static WSA_STARTED: AtomicU32 = AtomicU32::new(0);
static NEXT_SOCKET: AtomicU64 = AtomicU64::new(0x1000);
static SOCKETS: Mutex<Option<HashMap<u64, Sock>>> = Mutex::new(None);

#[derive(Clone, Default)]
struct Sock {
    nonblock: bool,
    ty: i32,
    listening: bool,
    bound: Option<([u8; 28], usize)>,
}

fn wsa_err(e: u32) {
    teb::set_last_error(e);
}
fn sock_fail(e: u32) -> i32 {
    wsa_err(e);
    SOCKET_ERROR
}

fn with_socks<R>(f: impl FnOnce(&mut HashMap<u64, Sock>) -> R) -> R {
    let mut g = lock(&SOCKETS);
    f(g.get_or_insert_with(HashMap::new))
}

fn sock_get(s: u64) -> Option<Sock> {
    with_socks(|m| m.get(&s).cloned())
}

/// Look the socket up, setting WSAENOTSOCK if it is not ours.
fn sock_check(s: u64) -> Option<Sock> {
    let r = sock_get(s);
    if r.is_none() {
        wsa_err(WSAENOTSOCK);
    }
    r
}

fn started() -> bool {
    if WSA_STARTED.load(Ordering::SeqCst) == 0 {
        wsa_err(WSANOTINITIALISED);
        false
    } else {
        true
    }
}

fn new_socket(af: i32, ty: i32) -> u64 {
    if !started() {
        return INVALID_SOCKET;
    }
    if !matches!(af, 0 | AF_INET | AF_INET6) {
        wsa_err(WSAEAFNOSUPPORT);
        return INVALID_SOCKET;
    }
    if !(1..=3).contains(&ty) && ty != 0 {
        wsa_err(WSAESOCKTNOSUPPORT);
        return INVALID_SOCKET;
    }
    let s = NEXT_SOCKET.fetch_add(4, Ordering::SeqCst);
    with_socks(|m| {
        m.insert(
            s,
            Sock {
                ty,
                ..Default::default()
            },
        )
    });
    s
}

/// Block a thread that real hardware would also block forever (nothing can
/// become ready on an offline machine) in bounded slices. Returns when `alive`
/// says the wait has been cancelled (e.g. the socket was closed).
fn block_in_slices(what: &'static str, alive: impl Fn() -> bool) {
    stub_once(
        what,
        "blocking call with nothing that can ever become ready; sleeping in 1 s slices (offline)",
    );
    while alive() {
        std::thread::sleep(Duration::from_secs(1));
    }
}

guest_fn! {
    fn WSAStartup(version: u16, data: *mut u8) -> i32 {
        if data.is_null() {
            return WSAEFAULT as i32;
        }
        let major = (version & 0xff) as u8;
        if major == 0 {
            return WSAVERNOTSUPPORTED as i32;
        }
        // Version 2.2 is the highest we offer; a lower request gets min(requested, 2.2).
        let (granted_major, granted_minor) = if major >= 2 { (2u8, 2u8) } else { (major, (version >> 8) as u8) };
        let granted = (granted_major as u16) | ((granted_minor as u16) << 8);
        unsafe {
            std::ptr::write_bytes(data, 0, 408);
            (data as *mut u16).write_unaligned(granted); // wVersion
            (data.add(2) as *mut u16).write_unaligned(0x0202); // wHighVersion
            write_cstr(data.add(16), 257, "WinSock 2.0");
            write_cstr(data.add(273), 129, "Running");
        }
        WSA_STARTED.fetch_add(1, Ordering::SeqCst);
        0
    }
}

guest_fn! {
    fn WSACleanup() -> i32 {
        let r = WSA_STARTED.try_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_sub(1));
        if r.is_err() {
            return sock_fail(WSANOTINITIALISED);
        }
        0
    }
}

guest_fn! { fn WSAGetLastError() -> i32 { teb::last_error() as i32 } }
guest_fn! { fn WSASetLastError(e: i32) { teb::set_last_error(e as u32) } }

guest_fn! { fn socket(af: i32, ty: i32, _protocol: i32) -> u64 { new_socket(af, ty) } }
guest_fn! {
    fn WSASocketW(af: i32, ty: i32, _protocol: i32, _info: *const u8, _group: u32, _flags: u32) -> u64 { new_socket(af, ty) }
}
guest_fn! {
    fn WSASocketA(af: i32, ty: i32, _protocol: i32, _info: *const u8, _group: u32, _flags: u32) -> u64 { new_socket(af, ty) }
}

guest_fn! {
    fn closesocket(s: u64) -> i32 {
        if with_socks(|m| m.remove(&s)).is_some() {
            0
        } else {
            sock_fail(WSAENOTSOCK)
        }
    }
}

guest_fn! {
    fn shutdown(s: u64, _how: i32) -> i32 {
        if sock_check(s).is_none() {
            return SOCKET_ERROR;
        }
        sock_fail(WSAENOTCONN)
    }
}

guest_fn! {
    fn bind(s: u64, name: *const u8, namelen: i32) -> i32 {
        if sock_check(s).is_none() {
            return SOCKET_ERROR;
        }
        if name.is_null() || namelen < 16 {
            return sock_fail(WSAEFAULT);
        }
        let n = (namelen as usize).min(28);
        let mut a = [0u8; 28];
        unsafe { std::ptr::copy_nonoverlapping(name, a.as_mut_ptr(), n) };
        // Assign an ephemeral port if the guest asked for port 0 (sin_port at offset 2).
        if a[2] == 0 && a[3] == 0 {
            static PORT: AtomicU32 = AtomicU32::new(49152);
            let p = PORT.fetch_add(1, Ordering::SeqCst) as u16;
            a[2..4].copy_from_slice(&p.to_be_bytes());
        }
        with_socks(|m| {
            if let Some(x) = m.get_mut(&s) {
                x.bound = Some((a, n));
            }
        });
        0
    }
}

guest_fn! {
    fn listen(s: u64, _backlog: i32) -> i32 {
        let Some(sk) = sock_check(s) else { return SOCKET_ERROR };
        if sk.bound.is_none() {
            return sock_fail(WSAEINVAL);
        }
        if sk.ty != 1 {
            return sock_fail(WSAEOPNOTSUPP);
        }
        with_socks(|m| {
            if let Some(x) = m.get_mut(&s) {
                x.listening = true;
            }
        });
        0
    }
}

guest_fn! {
    /// Nothing can ever connect to us: non-blocking sockets get WSAEWOULDBLOCK,
    /// blocking ones wait (in bounded slices) until the socket is closed.
    fn accept(s: u64, _addr: *mut u8, _addrlen: *mut i32) -> u64 {
        let Some(sk) = sock_check(s) else { return INVALID_SOCKET };
        if !sk.listening {
            wsa_err(WSAEINVAL);
            return INVALID_SOCKET;
        }
        if sk.nonblock {
            wsa_err(WSAEWOULDBLOCK);
            return INVALID_SOCKET;
        }
        block_in_slices("accept", || sock_get(s).is_some());
        wsa_err(WSAEINTR);
        INVALID_SOCKET
    }
}

guest_fn! {
    fn connect(s: u64, _name: *const u8, _namelen: i32) -> i32 {
        if sock_check(s).is_none() {
            return SOCKET_ERROR;
        }
        sock_fail(WSAENETUNREACH)
    }
}
guest_fn! {
    fn WSAConnect(s: u64, _name: *const u8, _namelen: i32, _cb: *const u8, _ca: *mut u8, _qs: *const u8, _qg: *const u8) -> i32 {
        if sock_check(s).is_none() {
            return SOCKET_ERROR;
        }
        sock_fail(WSAENETUNREACH)
    }
}

guest_fn! {
    fn send(s: u64, _buf: *const u8, _len: i32, _flags: i32) -> i32 {
        if sock_check(s).is_none() {
            return SOCKET_ERROR;
        }
        sock_fail(WSAENOTCONN)
    }
}
guest_fn! {
    fn sendto(s: u64, _buf: *const u8, _len: i32, _flags: i32, _to: *const u8, _tolen: i32) -> i32 {
        if sock_check(s).is_none() {
            return SOCKET_ERROR;
        }
        sock_fail(WSAENETUNREACH)
    }
}

fn recv_fail(s: u64) -> i32 {
    match sock_check(s) {
        None => SOCKET_ERROR,
        Some(sk) if sk.nonblock => sock_fail(WSAEWOULDBLOCK),
        Some(_) => sock_fail(WSAENOTCONN),
    }
}
guest_fn! { fn recv(s: u64, _buf: *mut u8, _len: i32, _flags: i32) -> i32 { recv_fail(s) } }
guest_fn! {
    fn recvfrom(s: u64, _buf: *mut u8, _len: i32, _flags: i32, _from: *mut u8, _fromlen: *mut i32) -> i32 { recv_fail(s) }
}
guest_fn! {
    fn WSASend(s: u64, _bufs: *const u8, _count: u32, sent: *mut u32, _flags: u32, _ov: *mut u8, _cr: *const u8) -> i32 {
        if !sent.is_null() {
            unsafe { sent.write_unaligned(0) };
        }
        if sock_check(s).is_none() {
            return SOCKET_ERROR;
        }
        sock_fail(WSAENOTCONN)
    }
}
guest_fn! {
    fn WSASendTo(s: u64, _bufs: *const u8, _count: u32, sent: *mut u32, _flags: u32, _to: *const u8, _tolen: i32, _ov: *mut u8, _cr: *const u8) -> i32 {
        if !sent.is_null() {
            unsafe { sent.write_unaligned(0) };
        }
        if sock_check(s).is_none() {
            return SOCKET_ERROR;
        }
        sock_fail(WSAENETUNREACH)
    }
}
guest_fn! {
    fn WSARecv(s: u64, _bufs: *const u8, _count: u32, got: *mut u32, _flags: *mut u32, _ov: *mut u8, _cr: *const u8) -> i32 {
        if !got.is_null() {
            unsafe { got.write_unaligned(0) };
        }
        recv_fail(s)
    }
}
guest_fn! {
    fn WSARecvFrom(s: u64, _bufs: *const u8, _count: u32, got: *mut u32, _flags: *mut u32, _from: *mut u8, _fromlen: *mut i32, _ov: *mut u8, _cr: *const u8) -> i32 {
        if !got.is_null() {
            unsafe { got.write_unaligned(0) };
        }
        recv_fail(s)
    }
}

guest_fn! {
    fn setsockopt(s: u64, _level: i32, _name: i32, _val: *const u8, _len: i32) -> i32 {
        if sock_check(s).is_none() { SOCKET_ERROR } else { 0 }
    }
}

guest_fn! {
    fn getsockopt(s: u64, level: i32, name: i32, val: *mut u8, len: *mut i32) -> i32 {
        let Some(sk) = sock_check(s) else { return SOCKET_ERROR };
        if val.is_null() || len.is_null() {
            return sock_fail(WSAEFAULT);
        }
        let cap = unsafe { len.read_unaligned() };
        if cap < 4 {
            return sock_fail(WSAEFAULT);
        }
        let v: i32 = if level == SOL_SOCKET {
            match name {
                0x1008 => sk.ty,                       // SO_TYPE
                0x1007 => 0,                           // SO_ERROR
                0x0002 => sk.listening as i32,         // SO_ACCEPTCONN
                0x1001 | 0x1002 => 65536,              // SO_SNDBUF / SO_RCVBUF
                _ => 0,
            }
        } else {
            0
        };
        unsafe {
            (val as *mut i32).write_unaligned(v);
            len.write_unaligned(4);
        }
        0
    }
}

guest_fn! {
    fn ioctlsocket(s: u64, cmd: i32, argp: *mut u32) -> i32 {
        let Some(_) = sock_check(s) else { return SOCKET_ERROR };
        if argp.is_null() {
            return sock_fail(WSAEFAULT);
        }
        match cmd as u32 {
            FIONBIO => {
                let nb = unsafe { argp.read_unaligned() } != 0;
                with_socks(|m| {
                    if let Some(x) = m.get_mut(&s) {
                        x.nonblock = nb;
                    }
                });
                0
            }
            0x4004_667F => {
                // FIONREAD: nothing is ever readable.
                unsafe { argp.write_unaligned(0) };
                0
            }
            0x4004_7307 => {
                // SIOCATMARK
                unsafe { argp.write_unaligned(0) };
                0
            }
            _ => sock_fail(WSAEINVAL),
        }
    }
}

const WSAID_CONNECTEX: [u8; 16] = [
    0xb9, 0xa2, 0x07, 0x25, 0xf3, 0xdd, 0x60, 0x46, 0x8e, 0xe9, 0x76, 0xe5, 0x8c, 0x74, 0x06, 0x3e,
];

guest_fn! {
    fn ConnectEx(s: u64, _name: *const u8, _namelen: i32, _sendbuf: *const u8, _sendlen: u32, sent: *mut u32, _ov: *mut u8) -> i32 {
        if !sent.is_null() {
            unsafe { sent.write_unaligned(0) };
        }
        if sock_check(s).is_none() {
            return 0;
        }
        wsa_err(WSAENETUNREACH);
        0
    }
}

guest_fn! {
    fn WSAIoctl(s: u64, code: u32, inbuf: *const u8, inlen: u32, outbuf: *mut u8, outlen: u32, ret: *mut u32, _ov: *mut u8, _cr: *const u8) -> i32 {
        let Some(_) = sock_check(s) else { return SOCKET_ERROR };
        if !ret.is_null() {
            unsafe { ret.write_unaligned(0) };
        }
        match code {
            FIONBIO => {
                if inbuf.is_null() || inlen < 4 {
                    return sock_fail(WSAEFAULT);
                }
                let nb = unsafe { (inbuf as *const u32).read_unaligned() } != 0;
                with_socks(|m| {
                    if let Some(x) = m.get_mut(&s) {
                        x.nonblock = nb;
                    }
                });
                0
            }
            SIO_GET_EXTENSION_FUNCTION_POINTER => {
                if inbuf.is_null() || inlen < 16 || outbuf.is_null() || outlen < 8 {
                    return sock_fail(WSAEFAULT);
                }
                let mut g = [0u8; 16];
                unsafe { std::ptr::copy_nonoverlapping(inbuf, g.as_mut_ptr(), 16) };
                if g == WSAID_CONNECTEX {
                    unsafe {
                        (outbuf as *mut usize).write_unaligned(crate::guest_addr!(ConnectEx));
                        if !ret.is_null() {
                            ret.write_unaligned(8);
                        }
                    }
                    0
                } else {
                    // AcceptEx, TransmitFile, DisconnectEx, WSARecvMsg ... : not offered offline.
                    stub_once("WSAIoctl(SIO_GET_EXTENSION_FUNCTION_POINTER)", "only ConnectEx is provided; other extension functions are refused");
                    sock_fail(WSAEINVAL)
                }
            }
            _ => 0, // keep-alive, buffer-size and similar tuning ioctls: accepted, no effect
        }
    }
}

guest_fn! {
    /// Events never fire (nothing can happen on an offline socket).
    fn WSAEventSelect(s: u64, _event: u64, _mask: i32) -> i32 {
        if sock_check(s).is_none() { SOCKET_ERROR } else { 0 }
    }
}

guest_fn! {
    fn WSAGetOverlappedResult(s: u64, _ov: *mut u8, transferred: *mut u32, _wait: i32, _flags: *mut u32) -> i32 {
        if !transferred.is_null() {
            unsafe { transferred.write_unaligned(0) };
        }
        let _ = sock_check(s);
        0
    }
}

guest_fn! {
    fn getsockname(s: u64, name: *mut u8, namelen: *mut i32) -> i32 {
        let Some(sk) = sock_check(s) else { return SOCKET_ERROR };
        let Some((a, n)) = sk.bound else { return sock_fail(WSAEINVAL) };
        if name.is_null() || namelen.is_null() {
            return sock_fail(WSAEFAULT);
        }
        let cap = unsafe { namelen.read_unaligned() };
        if cap < n as i32 {
            return sock_fail(WSAEFAULT);
        }
        unsafe {
            std::ptr::copy_nonoverlapping(a.as_ptr(), name, n);
            namelen.write_unaligned(n as i32);
        }
        0
    }
}

guest_fn! {
    fn getpeername(s: u64, _name: *mut u8, _namelen: *mut i32) -> i32 {
        if sock_check(s).is_none() {
            return SOCKET_ERROR;
        }
        sock_fail(WSAENOTCONN)
    }
}

// --- fd_set / select / poll ---------------------------------------------------

/// Windows `fd_set`: `u_int fd_count; SOCKET fd_array[64];` (array at offset 8).
unsafe fn fdset_clear(p: *mut u8) {
    if !p.is_null() {
        unsafe { (p as *mut u32).write_unaligned(0) };
    }
}
unsafe fn fdset_members(p: *const u8) -> Vec<u64> {
    if p.is_null() {
        return Vec::new();
    }
    let n = unsafe { (p as *const u32).read_unaligned() }.min(64) as usize;
    (0..n)
        .map(|i| unsafe { (p.add(8 + 8 * i) as *const u64).read_unaligned() })
        .collect()
}

guest_fn! {
    fn __WSAFDIsSet(s: u64, set: *const u8) -> i32 {
        unsafe { fdset_members(set) }.contains(&s) as i32
    }
}

guest_fn! {
    /// Nothing is ever ready: honour the timeout, then report 0 sockets.
    /// `nfds` is ignored (as on Windows).
    fn select(_nfds: i32, readfds: *mut u8, writefds: *mut u8, exceptfds: *mut u8, timeout: *const i32) -> i32 {
        let all = unsafe { [fdset_members(readfds), fdset_members(writefds), fdset_members(exceptfds)] };
        let total: usize = all.iter().map(|v| v.len()).sum();
        if total == 0 {
            return sock_fail(WSAEINVAL);
        }
        if !started() {
            return SOCKET_ERROR;
        }
        if all.iter().flatten().any(|s| sock_get(*s).is_none()) {
            return sock_fail(WSAENOTSOCK);
        }
        unsafe {
            fdset_clear(readfds);
            fdset_clear(writefds);
            fdset_clear(exceptfds);
        }
        if timeout.is_null() {
            let socks: Vec<u64> = all.into_iter().flatten().collect();
            block_in_slices("select", || socks.iter().all(|s| sock_get(*s).is_some()));
            return sock_fail(WSAENOTSOCK);
        }
        let (sec, usec) = unsafe { (timeout.read_unaligned(), timeout.add(1).read_unaligned()) };
        if sec < 0 || usec < 0 {
            return sock_fail(WSAEINVAL);
        }
        std::thread::sleep(Duration::from_secs(sec as u64) + Duration::from_micros(usec as u64));
        0
    }
}

guest_fn! {
    /// WSAPOLLFD is { SOCKET fd; SHORT events; SHORT revents; } = 16 bytes.
    fn WSAPoll(fds: *mut u8, nfds: u32, timeout: i32) -> i32 {
        if !started() {
            return SOCKET_ERROR;
        }
        if fds.is_null() || nfds == 0 {
            return sock_fail(WSAEINVAL);
        }
        let mut invalid = 0;
        for i in 0..nfds as usize {
            unsafe {
                let e = fds.add(16 * i);
                let s = (e as *const u64).read_unaligned();
                let rev = if sock_get(s).is_some() { 0u16 } else { invalid += 1; 0x0004 /* POLLNVAL */ };
                (e.add(10) as *mut u16).write_unaligned(rev);
            }
        }
        if invalid > 0 {
            return invalid;
        }
        if timeout < 0 {
            let socks: Vec<u64> = (0..nfds as usize).map(|i| unsafe { (fds.add(16 * i) as *const u64).read_unaligned() }).collect();
            block_in_slices("WSAPoll", || socks.iter().all(|s| sock_get(*s).is_some()));
            return 0;
        }
        std::thread::sleep(Duration::from_millis(timeout as u64));
        0
    }
}

// --- byte order / address text ---------------------------------------------------

guest_fn! { fn htons(v: u16) -> u16 { v.to_be() } }
guest_fn! { fn ntohs(v: u16) -> u16 { u16::from_be(v) } }
guest_fn! { fn htonl(v: u32) -> u32 { v.to_be() } }
guest_fn! { fn ntohl(v: u32) -> u32 { u32::from_be(v) } }

/// `inet_addr` semantics (a, a.b, a.b.c, a.b.c.d; each part decimal, 0x hex or 0 octal).
/// Returns the address in network byte order (as stored in memory), `None` if malformed.
fn parse_inet_addr(s: &str) -> Option<u32> {
    let parts: Vec<&str> = s.split('.').collect();
    if parts.is_empty() || parts.len() > 4 {
        return None;
    }
    let mut vals = Vec::new();
    for p in &parts {
        let (digits, radix) = if let Some(h) = p.strip_prefix("0x").or_else(|| p.strip_prefix("0X"))
        {
            (h, 16)
        } else if p.len() > 1 && p.starts_with('0') {
            (&p[1..], 8)
        } else {
            (*p, 10)
        };
        if digits.is_empty() && radix == 16 {
            return None;
        }
        if digits.is_empty() || !digits.chars().all(|c| c.is_digit(radix)) {
            return None;
        }
        vals.push(u64::from_str_radix(digits, radix).ok()?);
    }
    let last = *vals.last()?;
    let lead = &vals[..vals.len() - 1];
    if lead.iter().any(|v| *v > 255) {
        return None;
    }
    let max_last = 1u64 << (8 * (5 - vals.len()) as u32);
    if last >= max_last {
        return None;
    }
    let mut host = last;
    for (i, v) in lead.iter().enumerate() {
        host |= v << (8 * (3 - i) as u32);
    }
    Some((host as u32).to_be())
}

guest_fn! {
    fn inet_addr(s: *const u8) -> u32 {
        if s.is_null() {
            return 0xFFFF_FFFF;
        }
        parse_inet_addr(&unsafe { crate::util::cstr(s) }).unwrap_or(0xFFFF_FFFF)
    }
}

thread_local! {
    static NTOA_BUF: RefCell<[u8; 16]> = const { RefCell::new([0; 16]) };
}

guest_fn! {
    /// `in_addr` is passed by value (4 bytes, network order as stored in memory).
    fn inet_ntoa(addr: u32) -> *const u8 {
        let b = addr.to_le_bytes();
        let text = format!("{}.{}.{}.{}", b[0], b[1], b[2], b[3]);
        NTOA_BUF.with(|buf| {
            let mut buf = buf.borrow_mut();
            unsafe { write_cstr(buf.as_mut_ptr(), 16, &text) };
            buf.as_ptr()
        })
    }
}

fn pton(af: i32, text: &str, dst: *mut u8) -> i32 {
    use std::str::FromStr;
    if dst.is_null() {
        wsa_err(WSAEFAULT);
        return -1;
    }
    match af {
        AF_INET => match std::net::Ipv4Addr::from_str(text) {
            Ok(a) => {
                unsafe { std::ptr::copy_nonoverlapping(a.octets().as_ptr(), dst, 4) };
                1
            }
            Err(_) => 0,
        },
        AF_INET6 => match std::net::Ipv6Addr::from_str(text) {
            Ok(a) => {
                unsafe { std::ptr::copy_nonoverlapping(a.octets().as_ptr(), dst, 16) };
                1
            }
            Err(_) => 0,
        },
        _ => {
            wsa_err(WSAEAFNOSUPPORT);
            -1
        }
    }
}

fn ntop_text(af: i32, src: *const u8) -> Option<String> {
    if src.is_null() {
        wsa_err(WSAEFAULT);
        return None;
    }
    match af {
        AF_INET => {
            let mut o = [0u8; 4];
            unsafe { std::ptr::copy_nonoverlapping(src, o.as_mut_ptr(), 4) };
            Some(std::net::Ipv4Addr::from(o).to_string())
        }
        AF_INET6 => {
            let mut o = [0u8; 16];
            unsafe { std::ptr::copy_nonoverlapping(src, o.as_mut_ptr(), 16) };
            Some(std::net::Ipv6Addr::from(o).to_string())
        }
        _ => {
            wsa_err(WSAEAFNOSUPPORT);
            None
        }
    }
}

guest_fn! { fn inet_pton(af: i32, src: *const u8, dst: *mut u8) -> i32 {
    if src.is_null() { wsa_err(WSAEFAULT); return -1; }
    pton(af, &unsafe { crate::util::cstr(src) }, dst)
} }
guest_fn! { fn InetPtonW(af: i32, src: *const u16, dst: *mut u8) -> i32 {
    if src.is_null() { wsa_err(WSAEFAULT); return -1; }
    pton(af, &unsafe { wstr(src) }, dst)
} }
guest_fn! { fn inet_ntop(af: i32, src: *const u8, dst: *mut u8, size: usize) -> *const u8 {
    let Some(t) = ntop_text(af, src) else { return std::ptr::null() };
    if dst.is_null() || t.len() + 1 > size { wsa_err(WSAEFAULT); return std::ptr::null(); }
    unsafe { write_cstr(dst, size, &t) };
    dst
} }
guest_fn! { fn InetNtopW(af: i32, src: *const u8, dst: *mut u16, size: usize) -> *const u16 {
    let Some(t) = ntop_text(af, src) else { return std::ptr::null() };
    if dst.is_null() || t.encode_utf16().count() + 1 > size { wsa_err(WSAEFAULT); return std::ptr::null(); }
    unsafe { write_wstr(dst, size, &t) };
    dst
} }

// --- name resolution --------------------------------------------------------------

guest_fn! {
    fn gethostname(name: *mut u8, namelen: i32) -> i32 {
        if !started() {
            return SOCKET_ERROR;
        }
        if name.is_null() || namelen < 5 {
            return sock_fail(WSAEFAULT);
        }
        unsafe { write_cstr(name, namelen as usize, "xbox") };
        0
    }
}
guest_fn! {
    fn GetHostNameW(name: *mut u16, namelen: i32) -> i32 {
        if !started() {
            return SOCKET_ERROR;
        }
        if name.is_null() || namelen < 5 {
            return sock_fail(WSAEFAULT);
        }
        unsafe { write_wstr(name, namelen as usize, "xbox") };
        0
    }
}

guest_fn! {
    fn gethostbyname(_name: *const u8) -> *const u8 {
        if !started() {
            return std::ptr::null();
        }
        wsa_err(WSAHOST_NOT_FOUND);
        std::ptr::null()
    }
}
guest_fn! {
    fn gethostbyaddr(_addr: *const u8, _len: i32, _ty: i32) -> *const u8 {
        wsa_err(WSAHOST_NOT_FOUND);
        std::ptr::null()
    }
}
guest_fn! { fn getprotobyname(_name: *const u8) -> *const u8 { wsa_err(WSANO_DATA); std::ptr::null() } }
guest_fn! { fn getservbyname(_name: *const u8, _proto: *const u8) -> *const u8 { wsa_err(WSANO_DATA); std::ptr::null() } }

fn eai_noname() -> i32 {
    wsa_err(WSAHOST_NOT_FOUND);
    WSAHOST_NOT_FOUND as i32
}

guest_fn! {
    /// Never allocates a result, so `freeaddrinfo` has nothing to free.
    fn getaddrinfo(_node: *const u8, _service: *const u8, _hints: *const u8, res: *mut *mut u8) -> i32 {
        if !res.is_null() {
            unsafe { res.write_unaligned(std::ptr::null_mut()) };
        }
        eai_noname()
    }
}
guest_fn! {
    fn GetAddrInfoW(_node: *const u16, _service: *const u16, _hints: *const u8, res: *mut *mut u8) -> i32 {
        if !res.is_null() {
            unsafe { res.write_unaligned(std::ptr::null_mut()) };
        }
        eai_noname()
    }
}
guest_fn! {
    fn GetAddrInfoExW(_name: *const u16, _service: *const u16, _ns: u32, _nsid: *const u8, _hints: *const u8, res: *mut *mut u8,
                      _timeout: *const u8, _ov: *mut u8, _cr: *const u8, _handle: *mut u64) -> i32 {
        if !res.is_null() {
            unsafe { res.write_unaligned(std::ptr::null_mut()) };
        }
        eai_noname()
    }
}
guest_fn! { fn getnameinfo(_sa: *const u8, _salen: i32, _host: *mut u8, _hostlen: u32, _serv: *mut u8, _servlen: u32, _flags: i32) -> i32 { eai_noname() } }
guest_fn! { fn freeaddrinfo(_ai: *mut u8) {} }
guest_fn! { fn FreeAddrInfoW(_ai: *mut u8) {} }
guest_fn! { fn FreeAddrInfoExW(_ai: *mut u8) {} }

// ---------------------------------------------------------------------------
// WinHTTP
// ---------------------------------------------------------------------------

const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_WINHTTP_INVALID_OPTION: u32 = 12009;
const ERROR_WINHTTP_INCORRECT_HANDLE_TYPE: u32 = 12018;
const ERROR_WINHTTP_INCORRECT_HANDLE_STATE: u32 = 12019;
const ERROR_WINHTTP_CANNOT_CONNECT: u32 = 12029;
const ERROR_WINHTTP_INVALID_URL: u32 = 12005;
const ERROR_WINHTTP_UNRECOGNIZED_SCHEME: u32 = 12006;

const WINHTTP_FLAG_ASYNC: u32 = 0x1000_0000;
const WINHTTP_ACCESS_TYPE_NO_PROXY: u32 = 1;
const STATUS_HANDLE_CLOSING: u32 = 0x0000_0800;
const STATUS_REQUEST_ERROR: u32 = 0x0020_0000;
const WINHTTP_API_SEND_REQUEST: usize = 5;
const WINHTTP_OPTION_CONTEXT_VALUE: u32 = 45;
const WINHTTP_INVALID_STATUS_CALLBACK: usize = usize::MAX;

#[derive(Clone, Copy, PartialEq, Eq)]
enum HKind {
    Session,
    Connect,
    Request,
}

struct HInet {
    kind: HKind,
    parent: u64,
    is_async: bool,
    callback: usize,
    notify_flags: u32,
    context: usize,
    options: HashMap<u32, Vec<u8>>,
}

static HINTERNETS: Mutex<Option<HashMap<u64, HInet>>> = Mutex::new(None);
static NEXT_HINTERNET: AtomicU64 = AtomicU64::new(0x5748_0000);

fn hnew(
    kind: HKind,
    parent: u64,
    is_async: bool,
    callback: usize,
    notify_flags: u32,
    context: usize,
) -> u64 {
    let h = NEXT_HINTERNET.fetch_add(8, Ordering::SeqCst);
    lock(&HINTERNETS).get_or_insert_with(HashMap::new).insert(
        h,
        HInet {
            kind,
            parent,
            is_async,
            callback,
            notify_flags,
            context,
            options: HashMap::new(),
        },
    );
    h
}

/// Run `f` on the handle, or fail with ERROR_WINHTTP_INCORRECT_HANDLE_TYPE.
fn hwith<R>(h: u64, f: impl FnOnce(&mut HInet) -> R) -> Option<R> {
    let mut g = lock(&HINTERNETS);
    g.get_or_insert_with(HashMap::new).get_mut(&h).map(f)
}

fn hfail(e: u32) -> i32 {
    teb::set_last_error(e);
    0
}

/// Deliver a status callback to the guest from a fresh helper thread.
fn spawn_callback(cb: usize, handle: u64, ctx: usize, status: u32, info: Vec<u8>) {
    std::thread::spawn(move || {
        unsafe { teb::setup_thread() };
        // Let the guest finish returning from the call that triggered us, as with real async I/O.
        std::thread::sleep(Duration::from_millis(2));
        let (ptr, len) = if info.is_empty() {
            (0u64, 0u64)
        } else {
            (info.as_ptr() as u64, info.len() as u64)
        };
        unsafe { cpu::call5(cb, handle, ctx as u64, status as u64, ptr, len) };
        drop(info);
    });
}

guest_fn! {
    fn WinHttpOpen(_agent: *const u16, _access: u32, _proxy: *const u16, _bypass: *const u16, flags: u32) -> u64 {
        hnew(HKind::Session, 0, flags & WINHTTP_FLAG_ASYNC != 0, 0, 0, 0)
    }
}

guest_fn! {
    fn WinHttpConnect(session: u64, server: *const u16, port: u16, _reserved: u32) -> u64 {
        if server.is_null() {
            teb::set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some((kind, a, cb, nf, ctx)) = hwith(session, |s| (s.kind, s.is_async, s.callback, s.notify_flags, s.context)) else {
            teb::set_last_error(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
            return 0;
        };
        if kind != HKind::Session {
            teb::set_last_error(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
            return 0;
        }
        let _ = (unsafe { wstr(server) }, port);
        hnew(HKind::Connect, session, a, cb, nf, ctx)
    }
}

guest_fn! {
    fn WinHttpOpenRequest(connect: u64, _verb: *const u16, _object: *const u16, _version: *const u16, _referrer: *const u16,
                          _accept: *const *const u16, _flags: u32) -> u64 {
        let Some((kind, a, cb, nf, ctx)) = hwith(connect, |s| (s.kind, s.is_async, s.callback, s.notify_flags, s.context)) else {
            teb::set_last_error(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
            return 0;
        };
        if kind != HKind::Connect {
            teb::set_last_error(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
            return 0;
        }
        hnew(HKind::Request, connect, a, cb, nf, ctx)
    }
}

fn close_tree(h: u64) -> bool {
    // Collect h and every descendant, remove them, then announce HANDLE_CLOSING.
    let mut closing: Vec<(u64, usize, u32, usize)> = Vec::new();
    {
        let mut g = lock(&HINTERNETS);
        let m = g.get_or_insert_with(HashMap::new);
        if !m.contains_key(&h) {
            return false;
        }
        let mut order = vec![h];
        let mut i = 0;
        while i < order.len() {
            let p = order[i];
            order.extend(m.iter().filter(|(_, v)| v.parent == p).map(|(k, _)| *k));
            i += 1;
        }
        for k in order.into_iter().rev() {
            if let Some(v) = m.remove(&k) {
                closing.push((k, v.callback, v.notify_flags, v.context));
            }
        }
    }
    for (k, cb, nf, ctx) in closing {
        if cb != 0 && nf & STATUS_HANDLE_CLOSING != 0 {
            spawn_callback(cb, k, ctx, STATUS_HANDLE_CLOSING, Vec::new());
        }
    }
    true
}

guest_fn! {
    fn WinHttpCloseHandle(h: u64) -> i32 {
        if close_tree(h) { 1 } else { hfail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE) }
    }
}

guest_fn! {
    fn WinHttpSetStatusCallback(h: u64, cb: usize, flags: u32, _reserved: usize) -> usize {
        match hwith(h, |s| {
            let prev = s.callback;
            s.callback = cb;
            s.notify_flags = flags;
            prev
        }) {
            Some(p) => p,
            None => {
                teb::set_last_error(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
                WINHTTP_INVALID_STATUS_CALLBACK
            }
        }
    }
}

guest_fn! {
    fn WinHttpSetTimeouts(h: u64, resolve: i32, connect: i32, send: i32, receive: i32) -> i32 {
        if resolve < -1 || connect < -1 || send < -1 || receive < -1 {
            return hfail(ERROR_INVALID_PARAMETER);
        }
        let r = hwith(h, |s| {
            for (opt, v) in [(2u32, resolve), (3, connect), (5, send), (6, receive)] {
                s.options.insert(opt, v.to_le_bytes().to_vec());
            }
        });
        if r.is_some() { 1 } else { hfail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE) }
    }
}

guest_fn! {
    fn WinHttpSetOption(h: u64, option: u32, buf: *const u8, len: u32) -> i32 {
        if h == 0 {
            // Global options (e.g. WINHTTP_OPTION_WORKER_THREAD_COUNT): accepted.
            return 1;
        }
        let data = if buf.is_null() || len == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(buf, len as usize) }.to_vec()
        };
        let r = hwith(h, |s| {
            if option == WINHTTP_OPTION_CONTEXT_VALUE && data.len() >= 8 {
                s.context = usize::from_le_bytes(data[..8].try_into().unwrap());
            }
            s.options.insert(option, data);
        });
        if r.is_some() { 1 } else { hfail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE) }
    }
}

guest_fn! {
    fn WinHttpQueryOption(h: u64, option: u32, buf: *mut u8, len: *mut u32) -> i32 {
        if len.is_null() {
            return hfail(ERROR_INVALID_PARAMETER);
        }
        let Some(val) = hwith(h, |s| {
            if option == WINHTTP_OPTION_CONTEXT_VALUE {
                Some((s.context as u64).to_le_bytes().to_vec())
            } else {
                s.options.get(&option).cloned()
            }
        }) else {
            return hfail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
        };
        let Some(val) = val else { return hfail(ERROR_WINHTTP_INVALID_OPTION) };
        let cap = unsafe { len.read_unaligned() } as usize;
        unsafe { len.write_unaligned(val.len() as u32) };
        if buf.is_null() || cap < val.len() {
            return hfail(ERROR_INSUFFICIENT_BUFFER);
        }
        unsafe { std::ptr::copy_nonoverlapping(val.as_ptr(), buf, val.len()) };
        1
    }
}

guest_fn! {
    fn WinHttpAddRequestHeaders(req: u64, _headers: *const u16, _len: u32, _modifiers: u32) -> i32 {
        match hwith(req, |s| s.kind) {
            Some(HKind::Request) => 1,
            _ => hfail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE),
        }
    }
}

guest_fn! {
    fn WinHttpSendRequest(req: u64, _headers: *const u16, _hlen: u32, _optional: *const u8, _optlen: u32, _total: u32, ctx: usize) -> i32 {
        let Some((kind, is_async, cb, nf, rctx)) = hwith(req, |s| {
            if ctx != 0 {
                s.context = ctx;
            }
            (s.kind, s.is_async, s.callback, s.notify_flags, s.context)
        }) else {
            return hfail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
        };
        if kind != HKind::Request {
            return hfail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
        }
        if !is_async {
            return hfail(ERROR_WINHTTP_CANNOT_CONNECT);
        }
        // Asynchronous session: succeed now, report the failure through the callback.
        if cb != 0 && nf & STATUS_REQUEST_ERROR != 0 {
            let mut info = vec![0u8; 16]; // WINHTTP_ASYNC_RESULT { DWORD_PTR dwResult; DWORD dwError; }
            info[..8].copy_from_slice(&(WINHTTP_API_SEND_REQUEST as u64).to_le_bytes());
            info[8..12].copy_from_slice(&ERROR_WINHTTP_CANNOT_CONNECT.to_le_bytes());
            spawn_callback(cb, req, rctx, STATUS_REQUEST_ERROR, info);
        }
        1
    }
}

fn wh_not_ready() -> i32 {
    hfail(ERROR_WINHTTP_INCORRECT_HANDLE_STATE)
}
guest_fn! { fn WinHttpReceiveResponse(_req: u64, _reserved: usize) -> i32 { wh_not_ready() } }
guest_fn! { fn WinHttpQueryHeaders(_req: u64, _level: u32, _name: *const u16, _buf: *mut u8, _len: *mut u32, _index: *mut u32) -> i32 { wh_not_ready() } }
guest_fn! { fn WinHttpQueryDataAvailable(_req: u64, _avail: *mut u32) -> i32 { wh_not_ready() } }
guest_fn! { fn WinHttpReadData(_req: u64, _buf: *mut u8, _len: u32, _read: *mut u32) -> i32 { wh_not_ready() } }
guest_fn! { fn WinHttpWriteData(_req: u64, _buf: *const u8, _len: u32, _written: *mut u32) -> i32 { wh_not_ready() } }

guest_fn! {
    /// WINHTTP_CURRENT_USER_IE_PROXY_CONFIG: { BOOL fAutoDetect; LPWSTR url; LPWSTR proxy; LPWSTR bypass; } (32 bytes).
    fn WinHttpGetIEProxyConfigForCurrentUser(cfg: *mut u8) -> i32 {
        if cfg.is_null() {
            return hfail(ERROR_INVALID_PARAMETER);
        }
        unsafe { std::ptr::write_bytes(cfg, 0, 32) };
        1
    }
}

/// WINHTTP_PROXY_INFO: { DWORD dwAccessType; LPWSTR proxy; LPWSTR bypass; } (24 bytes) = no proxy.
unsafe fn no_proxy_info(info: *mut u8) {
    if !info.is_null() {
        unsafe {
            std::ptr::write_bytes(info, 0, 24);
            (info as *mut u32).write_unaligned(WINHTTP_ACCESS_TYPE_NO_PROXY);
        }
    }
}
guest_fn! {
    fn WinHttpGetDefaultProxyConfiguration(info: *mut u8) -> i32 {
        if info.is_null() {
            return hfail(ERROR_INVALID_PARAMETER);
        }
        unsafe { no_proxy_info(info) };
        1
    }
}
guest_fn! {
    fn WinHttpGetProxyForUrl(_session: u64, _url: *const u16, _options: *const u8, info: *mut u8) -> i32 {
        if info.is_null() {
            return hfail(ERROR_INVALID_PARAMETER);
        }
        unsafe { no_proxy_info(info) };
        1
    }
}

guest_fn! { fn WinHttpWebSocketCompleteUpgrade(_req: u64, _ctx: usize) -> u64 { teb::set_last_error(ERROR_WINHTTP_INCORRECT_HANDLE_STATE); 0 } }
guest_fn! { fn WinHttpWebSocketSend(_ws: u64, _ty: u32, _buf: *const u8, _len: u32) -> u32 { ERROR_WINHTTP_INCORRECT_HANDLE_STATE } }
guest_fn! { fn WinHttpWebSocketReceive(_ws: u64, _buf: *mut u8, _len: u32, _read: *mut u32, _ty: *mut u32) -> u32 { ERROR_WINHTTP_INCORRECT_HANDLE_STATE } }
guest_fn! { fn WinHttpWebSocketClose(_ws: u64, _status: u16, _reason: *const u8, _len: u32) -> u32 { ERROR_WINHTTP_INCORRECT_HANDLE_STATE } }
guest_fn! { fn WinHttpWebSocketShutdown(_ws: u64, _status: u16, _reason: *const u8, _len: u32) -> u32 { ERROR_WINHTTP_INCORRECT_HANDLE_STATE } }
guest_fn! { fn WinHttpWebSocketQueryCloseStatus(_ws: u64, _status: *mut u16, _reason: *mut u8, _len: u32, _needed: *mut u32) -> u32 { ERROR_WINHTTP_INCORRECT_HANDLE_STATE } }

// --- WinHttpCrackUrl -----------------------------------------------------------------

/// Byte offsets of URL_COMPONENTS on x64 (104 bytes).
mod uc {
    pub const SIZE: u32 = 104;
    pub const SCHEME: usize = 8;
    pub const SCHEME_LEN: usize = 16;
    pub const N_SCHEME: usize = 20;
    pub const HOST: usize = 24;
    pub const HOST_LEN: usize = 32;
    pub const PORT: usize = 36;
    pub const USER: usize = 40;
    pub const USER_LEN: usize = 48;
    pub const PASS: usize = 56;
    pub const PASS_LEN: usize = 64;
    pub const PATH: usize = 72;
    pub const PATH_LEN: usize = 80;
    pub const EXTRA: usize = 88;
    pub const EXTRA_LEN: usize = 96;
}

/// Parsed component ranges (UTF-16 code unit indices into the URL).
#[derive(Debug, PartialEq, Eq)]
struct CrackedUrl {
    scheme: (usize, usize),
    n_scheme: u32,
    host: (usize, usize),
    port: u16,
    user: (usize, usize),
    pass: (usize, usize),
    path: (usize, usize),
    extra: (usize, usize),
}

fn crack(url: &[u16]) -> Result<CrackedUrl, u32> {
    let find = |from: usize, pred: &dyn Fn(u16) -> bool| {
        url[from..]
            .iter()
            .position(|&c| pred(c))
            .map(|i| i + from)
            .unwrap_or(url.len())
    };
    if url.is_empty() {
        return Err(ERROR_WINHTTP_INVALID_URL);
    }
    let colon = url
        .iter()
        .position(|&c| c == b':' as u16)
        .ok_or(ERROR_WINHTTP_UNRECOGNIZED_SCHEME)?;
    let scheme: String = url[..colon]
        .iter()
        .map(|&c| char::from_u32(c as u32).unwrap_or('?').to_ascii_lowercase())
        .collect();
    let (n_scheme, default_port) = match scheme.as_str() {
        "http" => (1u32, 80u16),
        "https" => (2, 443),
        _ => return Err(ERROR_WINHTTP_UNRECOGNIZED_SCHEME),
    };
    let rest = colon + 1;
    if url.len() < rest + 2 || url[rest] != b'/' as u16 || url[rest + 1] != b'/' as u16 {
        return Err(ERROR_WINHTTP_INVALID_URL);
    }
    let auth_start = rest + 2;
    let auth_end = find(auth_start, &|c| {
        c == b'/' as u16 || c == b'?' as u16 || c == b'#' as u16
    });
    // userinfo
    let at = url[auth_start..auth_end]
        .iter()
        .rposition(|&c| c == b'@' as u16)
        .map(|i| i + auth_start);
    let (mut user, mut pass) = ((auth_start, auth_start), (auth_start, auth_start));
    let host_start = match at {
        Some(a) => {
            match url[auth_start..a].iter().position(|&c| c == b':' as u16) {
                Some(c) => {
                    user = (auth_start, auth_start + c);
                    pass = (auth_start + c + 1, a);
                }
                None => user = (auth_start, a),
            }
            a + 1
        }
        None => auth_start,
    };
    // host[:port] (IPv6 literals in brackets keep their brackets)
    let hp = &url[host_start..auth_end];
    let search_from = if hp.first() == Some(&(b'[' as u16)) {
        hp.iter()
            .position(|&c| c == b']' as u16)
            .ok_or(ERROR_WINHTTP_INVALID_URL)?
            + 1
    } else {
        0
    };
    let (host, port) = match hp[search_from..].iter().position(|&c| c == b':' as u16) {
        Some(i) => {
            let colon = host_start + search_from + i;
            let digits = &url[colon + 1..auth_end];
            let mut p: u32 = 0;
            if digits.is_empty() || digits.len() > 5 {
                return Err(ERROR_WINHTTP_INVALID_URL);
            }
            for &d in digits {
                if !(b'0' as u16..=b'9' as u16).contains(&d) {
                    return Err(ERROR_WINHTTP_INVALID_URL);
                }
                p = p * 10 + (d - b'0' as u16) as u32;
            }
            if p == 0 || p > 65535 {
                return Err(ERROR_WINHTTP_INVALID_URL);
            }
            ((host_start, colon), p as u16)
        }
        None => ((host_start, auth_end), default_port),
    };
    if host.0 == host.1 {
        return Err(ERROR_WINHTTP_INVALID_URL);
    }
    let path_end = find(auth_end, &|c| c == b'?' as u16 || c == b'#' as u16);
    Ok(CrackedUrl {
        scheme: (0, colon),
        n_scheme,
        host,
        port,
        user,
        pass,
        path: (auth_end, path_end),
        extra: (path_end, url.len()),
    })
}

guest_fn! {
    fn WinHttpCrackUrl(url: *const u16, url_len: u32, _flags: u32, comps: *mut u8) -> i32 {
        if url.is_null() || comps.is_null() {
            return hfail(ERROR_INVALID_PARAMETER);
        }
        if unsafe { (comps as *const u32).read_unaligned() } != uc::SIZE {
            return hfail(ERROR_INVALID_PARAMETER);
        }
        let len = if url_len == 0 {
            let mut n = 0;
            while unsafe { url.add(n).read_unaligned() } != 0 { n += 1; }
            n
        } else {
            url_len as usize
        };
        let u: Vec<u16> = (0..len).map(|i| unsafe { url.add(i).read_unaligned() }).collect();
        let c = match crack(&u) {
            Ok(c) => c,
            Err(e) => return hfail(e),
        };
        // First pass: make sure every caller-supplied buffer is large enough, so we fail atomically.
        let parts = [
            (uc::SCHEME, uc::SCHEME_LEN, c.scheme),
            (uc::HOST, uc::HOST_LEN, c.host),
            (uc::USER, uc::USER_LEN, c.user),
            (uc::PASS, uc::PASS_LEN, c.pass),
            (uc::PATH, uc::PATH_LEN, c.path),
            (uc::EXTRA, uc::EXTRA_LEN, c.extra),
        ];
        let mut short = false;
        unsafe {
            for (po, lo, (a, b)) in parts {
                let pp = (comps.add(po) as *const *mut u16).read_unaligned();
                let cap = (comps.add(lo) as *const u32).read_unaligned() as usize;
                let n = b - a;
                if !pp.is_null() && n > 0 && cap < n + 1 {
                    (comps.add(lo) as *mut u32).write_unaligned((n + 1) as u32);
                    short = true;
                }
            }
        }
        if short {
            return hfail(ERROR_INSUFFICIENT_BUFFER);
        }
        unsafe {
            for (po, lo, (a, b)) in parts {
                let pp = (comps.add(po) as *const *mut u16).read_unaligned();
                let cap = (comps.add(lo) as *const u32).read_unaligned() as usize;
                let n = b - a;
                if !pp.is_null() {
                    if cap >= n + 1 {
                        std::ptr::copy_nonoverlapping(u.as_ptr().add(a), pp, n);
                        pp.add(n).write_unaligned(0);
                        (comps.add(lo) as *mut u32).write_unaligned(n as u32);
                    }
                } else if cap != 0 {
                    // Pointer-into-source mode.
                    (comps.add(po) as *mut *const u16).write_unaligned(url.add(a));
                    (comps.add(lo) as *mut u32).write_unaligned(n as u32);
                }
            }
            (comps.add(uc::N_SCHEME) as *mut u32).write_unaligned(c.n_scheme);
            (comps.add(uc::PORT) as *mut u16).write_unaligned(c.port);
        }
        1
    }
}

// ---------------------------------------------------------------------------
// crypt32: an always-empty certificate store
// ---------------------------------------------------------------------------

const CRYPT_E_NOT_FOUND: u32 = 0x8009_2004;
static CERT_STORES: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
static NEXT_STORE: AtomicU64 = AtomicU64::new(0x4352_0000);

fn new_store() -> u64 {
    let h = NEXT_STORE.fetch_add(8, Ordering::SeqCst);
    lock(&CERT_STORES)
        .get_or_insert_with(HashSet::new)
        .insert(h);
    h
}

guest_fn! { fn CertOpenSystemStoreW(_prov: usize, _name: *const u16) -> u64 { new_store() } }
guest_fn! { fn CertOpenStore(_prov: usize, _enc: u32, _crypt_prov: usize, _flags: u32, _para: *const u8) -> u64 { new_store() } }
guest_fn! {
    fn CertCloseStore(store: u64, _flags: u32) -> i32 {
        let removed = lock(&CERT_STORES).get_or_insert_with(HashSet::new).remove(&store);
        if removed { 1 } else { hfail(ERROR_INVALID_PARAMETER) }
    }
}
guest_fn! { fn CertEnumCertificatesInStore(_store: u64, _prev: usize) -> usize { teb::set_last_error(CRYPT_E_NOT_FOUND); 0 } }
guest_fn! {
    fn CertFindCertificateInStore(_store: u64, _enc: u32, _flags: u32, _ty: u32, _para: *const u8, _prev: usize) -> usize {
        teb::set_last_error(CRYPT_E_NOT_FOUND);
        0
    }
}
guest_fn! {
    fn CertFindChainInStore(_store: u64, _enc: u32, _flags: u32, _ty: u32, _para: *const u8, _prev: usize) -> usize {
        teb::set_last_error(CRYPT_E_NOT_FOUND);
        0
    }
}
guest_fn! { fn CertFreeCertificateChain(_chain: usize) {} }
guest_fn! { fn CertFreeCertificateContext(_ctx: usize) -> i32 { 1 } }

// ---------------------------------------------------------------------------
// Media Foundation (mfplat / mfreadwrite)
// ---------------------------------------------------------------------------

const S_OK: i32 = 0;
const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;

guest_fn! { fn MFStartup(_version: u32, _flags: u32) -> i32 { S_OK } }
guest_fn! { fn MFShutdown() -> i32 { S_OK } }

guest_fn! {
    /// 100 ns units since 1601-01-01 (same clock as FILETIME).
    fn MFGetSystemTime() -> i64 {
        let mut tv: libc::timeval = unsafe { std::mem::zeroed() };
        unsafe { libc::gettimeofday(&mut tv, std::ptr::null_mut()) };
        ((tv.tv_sec as i64 + 11_644_473_600) * 10_000_000) + tv.tv_usec as i64 * 10
    }
}

unsafe fn mf_unavailable(name: &'static str, out: *mut usize) -> i32 {
    stub_once(
        name,
        "Media Foundation object creation is not implemented (E_NOTIMPL)",
    );
    if !out.is_null() {
        unsafe { out.write_unaligned(0) };
    }
    E_NOTIMPL
}

guest_fn! { fn MFCreateAttributes(out: *mut usize, _init: u32) -> i32 { unsafe { mf_unavailable("MFCreateAttributes", out) } } }
guest_fn! { fn MFCreateMediaType(out: *mut usize) -> i32 { unsafe { mf_unavailable("MFCreateMediaType", out) } } }
guest_fn! { fn MFCreateSourceResolver(out: *mut usize) -> i32 { unsafe { mf_unavailable("MFCreateSourceResolver", out) } } }
guest_fn! {
    fn MFCreateSourceReaderFromMediaSource(_source: usize, _attrs: usize, out: *mut usize) -> i32 {
        unsafe { mf_unavailable("MFCreateSourceReaderFromMediaSource", out) }
    }
}
guest_fn! { fn MFCreateSourceReaderFromByteStream(_stream: usize, _attrs: usize, out: *mut usize) -> i32 {
    unsafe { mf_unavailable("MFCreateSourceReaderFromByteStream", out) }
} }
guest_fn! { fn MFCreateMFByteStreamOnStream(_stream: usize, out: *mut usize) -> i32 { unsafe { mf_unavailable("MFCreateMFByteStreamOnStream", out) } } }
guest_fn! { fn MFCreateSample(out: *mut usize) -> i32 { unsafe { mf_unavailable("MFCreateSample", out) } } }
guest_fn! { fn MFCreateMemoryBuffer(_max: u32, out: *mut usize) -> i32 { unsafe { mf_unavailable("MFCreateMemoryBuffer", out) } } }

// ---------------------------------------------------------------------------

pub fn register(r: &mut Registry) {
    // ws2_32: (ordinal, function) — ordinals per Wine's ws2_32 export table.
    macro_rules! ords {
        ($($n:expr => $f:ident),* $(,)?) => {
            $( r.add_ordinal("ws2_32.dll", $n, $crate::guest_addr!($f)); )*
        };
    }
    ords! {
        1 => accept, 2 => bind, 3 => closesocket, 4 => connect, 5 => getpeername, 6 => getsockname,
        7 => getsockopt, 8 => htonl, 9 => htons, 10 => ioctlsocket, 11 => inet_addr, 12 => inet_ntoa,
        13 => listen, 14 => ntohl, 15 => ntohs, 16 => recv, 17 => recvfrom, 18 => select, 19 => send,
        20 => sendto, 21 => setsockopt, 22 => shutdown, 23 => socket,
        51 => gethostbyaddr, 52 => gethostbyname, 53 => getprotobyname, 55 => getservbyname, 57 => gethostname,
        111 => WSAGetLastError, 112 => WSASetLastError, 115 => WSAStartup, 116 => WSACleanup, 151 => __WSAFDIsSet,
        // ordinals of the extended exports (also registered by name below)
        41 => WSAConnect, 59 => WSAEventSelect, 60 => WSAGetOverlappedResult, 70 => WSAIoctl, 80 => WSAPoll,
        82 => WSARecv, 84 => WSARecvFrom, 87 => WSASend, 90 => WSASendTo, 94 => WSASocketA, 95 => WSASocketW,
        25 => FreeAddrInfoExW, 26 => FreeAddrInfoW, 29 => GetAddrInfoExW, 30 => GetAddrInfoW,
        33 => InetNtopW, 34 => InetPtonW, 128 => freeaddrinfo, 129 => getaddrinfo, 130 => getnameinfo,
        131 => inet_ntop, 132 => inet_pton,
    }
    reg!(
        r,
        accept,
        bind,
        closesocket,
        connect,
        getpeername,
        getsockname,
        getsockopt,
        htonl,
        htons,
        ioctlsocket,
        inet_addr,
        inet_ntoa,
        listen,
        ntohl,
        ntohs,
        recv,
        recvfrom,
        select,
        send,
        sendto,
        setsockopt,
        shutdown,
        socket,
        gethostbyaddr,
        gethostbyname,
        getprotobyname,
        getservbyname,
        gethostname,
        WSAGetLastError,
        WSASetLastError,
        WSAStartup,
        WSACleanup,
        __WSAFDIsSet,
        WSAConnect,
        WSAEventSelect,
        WSAGetOverlappedResult,
        WSAIoctl,
        WSAPoll,
        WSARecv,
        WSARecvFrom,
        WSASend,
        WSASendTo,
        WSASocketA,
        WSASocketW,
        FreeAddrInfoExW,
        FreeAddrInfoW,
        GetAddrInfoExW,
        GetAddrInfoW,
        InetNtopW,
        InetPtonW,
        freeaddrinfo,
        getaddrinfo,
        getnameinfo,
        inet_ntop,
        inet_pton,
        GetHostNameW,
    );
    reg!(
        r,
        WinHttpOpen,
        WinHttpConnect,
        WinHttpOpenRequest,
        WinHttpCloseHandle,
        WinHttpSetStatusCallback,
        WinHttpSetTimeouts,
        WinHttpSetOption,
        WinHttpQueryOption,
        WinHttpAddRequestHeaders,
        WinHttpSendRequest,
        WinHttpReceiveResponse,
        WinHttpQueryHeaders,
        WinHttpQueryDataAvailable,
        WinHttpReadData,
        WinHttpWriteData,
        WinHttpGetIEProxyConfigForCurrentUser,
        WinHttpGetDefaultProxyConfiguration,
        WinHttpGetProxyForUrl,
        WinHttpWebSocketCompleteUpgrade,
        WinHttpWebSocketSend,
        WinHttpWebSocketReceive,
        WinHttpWebSocketClose,
        WinHttpWebSocketShutdown,
        WinHttpWebSocketQueryCloseStatus,
        WinHttpCrackUrl,
    );
    reg!(
        r,
        CertOpenSystemStoreW,
        CertOpenStore,
        CertCloseStore,
        CertEnumCertificatesInStore,
        CertFindCertificateInStore,
        CertFindChainInStore,
        CertFreeCertificateChain,
        CertFreeCertificateContext,
    );
    reg!(
        r,
        MFStartup,
        MFShutdown,
        MFGetSystemTime,
        MFCreateAttributes,
        MFCreateMediaType,
        MFCreateSourceResolver,
        MFCreateSourceReaderFromMediaSource,
        MFCreateSourceReaderFromByteStream,
        MFCreateMFByteStreamOnStream,
        MFCreateSample,
        MFCreateMemoryBuffer,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup() {
        unsafe { teb::setup_thread() };
    }

    fn w(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }

    fn start() {
        let mut d = [0u8; 408];
        unsafe { assert_eq!(WSAStartup(0x0202, d.as_mut_ptr()), 0) };
    }

    #[test]
    fn ordinals_resolve() {
        let mut r = Registry::default();
        register(&mut r);
        crate::registry::install(r);
        let list = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../analysis/host/families/net_media.txt"
        ))
        .ok();
        // Every ordinal the title is known to import resolves; the list file is optional (tests must not need game files).
        let needed: [u32; 25] = [
            1, 2, 3, 4, 6, 7, 9, 10, 11, 13, 16, 17, 18, 19, 20, 21, 22, 23, 52, 57, 111, 115, 151,
            112, 116,
        ];
        for n in needed {
            assert!(
                crate::registry::lookup_ordinal("ws2_32.dll", n).is_some(),
                "ordinal {n}"
            );
        }
        assert_eq!(
            crate::registry::lookup_ordinal("WS2_32.DLL", 23),
            crate::registry::lookup("socket"),
        );
        assert_eq!(
            crate::registry::lookup_ordinal("ws2_32.dll", 115),
            Some(WSAStartup as *const () as usize)
        );
        assert_eq!(
            crate::registry::lookup_ordinal("ws2_32.dll", 9),
            Some(htons as *const () as usize)
        );
        if let Some(l) = list {
            for line in l.lines() {
                if let Some(rest) = line.strip_prefix("ws2_32.dll!#") {
                    let n: u32 = rest.parse().unwrap();
                    assert!(
                        crate::registry::lookup_ordinal("ws2_32.dll", n).is_some(),
                        "listed ordinal {n}"
                    );
                } else if let Some((_, name)) = line.split_once('!') {
                    assert!(
                        crate::registry::lookup(name).is_some(),
                        "listed name {name}"
                    );
                }
            }
        }
    }

    #[test]
    fn wsa_startup_and_socket_errors() {
        setup();
        let mut d = [0xAAu8; 408];
        unsafe {
            assert_eq!(WSAStartup(0x0202, d.as_mut_ptr()), 0);
            assert_eq!(u16::from_le_bytes([d[0], d[1]]), 0x0202);
            assert_eq!(WSAStartup(0, d.as_mut_ptr()), WSAVERNOTSUPPORTED as i32);
            let s = socket(AF_INET, 1, 6);
            assert_ne!(s, INVALID_SOCKET);
            let sa = [2u8, 0, 0x1F, 0x90, 8, 8, 8, 8, 0, 0, 0, 0, 0, 0, 0, 0];
            assert_eq!(connect(s, sa.as_ptr(), 16), SOCKET_ERROR);
            assert_eq!(WSAGetLastError(), WSAENETUNREACH as i32);
            let mut buf = [0u8; 4];
            assert_eq!(send(s, buf.as_ptr(), 4, 0), SOCKET_ERROR);
            assert_eq!(WSAGetLastError(), WSAENOTCONN as i32);
            assert_eq!(recv(s, buf.as_mut_ptr(), 4, 0), SOCKET_ERROR);
            assert_eq!(WSAGetLastError(), WSAENOTCONN as i32);
            let mut nb = 1u32;
            assert_eq!(ioctlsocket(s, FIONBIO as i32, &mut nb), 0);
            assert_eq!(recv(s, buf.as_mut_ptr(), 4, 0), SOCKET_ERROR);
            assert_eq!(WSAGetLastError(), WSAEWOULDBLOCK as i32);
            assert_eq!(sendto(s, buf.as_ptr(), 4, 0, sa.as_ptr(), 16), SOCKET_ERROR);
            assert_eq!(WSAGetLastError(), WSAENETUNREACH as i32);
            assert_eq!(setsockopt(s, SOL_SOCKET, 0x1006, buf.as_ptr(), 4), 0);
            let mut v = [0u8; 4];
            let mut l = 4i32;
            assert_eq!(getsockopt(s, SOL_SOCKET, 0x1008, v.as_mut_ptr(), &mut l), 0);
            assert_eq!(i32::from_le_bytes(v), 1);
            assert_eq!(bind(s, sa.as_ptr(), 16), 0);
            assert_eq!(closesocket(s), 0);
            assert_eq!(closesocket(s), SOCKET_ERROR);
            assert_eq!(WSAGetLastError(), WSAENOTSOCK as i32);
            assert_eq!(connect(s, sa.as_ptr(), 16), SOCKET_ERROR);
            assert_eq!(WSAGetLastError(), WSAENOTSOCK as i32);
            assert_eq!(socket(99, 1, 0), INVALID_SOCKET);
            assert_eq!(WSAGetLastError(), WSAEAFNOSUPPORT as i32);
        }
    }

    #[test]
    fn last_error_is_per_thread() {
        setup();
        unsafe { WSASetLastError(1234) };
        std::thread::spawn(|| {
            setup();
            unsafe {
                assert_eq!(WSAGetLastError(), 0);
                WSASetLastError(55);
            }
        })
        .join()
        .unwrap();
        unsafe { assert_eq!(WSAGetLastError(), 1234) };
    }

    #[test]
    fn select_and_resolution() {
        setup();
        start();
        unsafe {
            let s = socket(AF_INET, 2, 17);
            let mut set = [0u8; 8 + 8 * 64];
            set[0] = 1;
            set[8..16].copy_from_slice(&s.to_le_bytes());
            assert_eq!(__WSAFDIsSet(s, set.as_ptr()), 1);
            assert_eq!(__WSAFDIsSet(s + 4, set.as_ptr()), 0);
            let tv = [0i32, 20_000];
            let t0 = std::time::Instant::now();
            assert_eq!(
                select(
                    0,
                    set.as_mut_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    tv.as_ptr()
                ),
                0
            );
            assert!(
                t0.elapsed() >= Duration::from_millis(15) && t0.elapsed() < Duration::from_secs(2)
            );
            assert_eq!(set[0], 0);
            assert_eq!(
                select(
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    tv.as_ptr()
                ),
                SOCKET_ERROR
            );
            assert_eq!(WSAGetLastError(), WSAEINVAL as i32);

            let name = b"example.com\0";
            assert!(gethostbyname(name.as_ptr()).is_null());
            assert_eq!(WSAGetLastError(), WSAHOST_NOT_FOUND as i32);
            let mut res: *mut u8 = 1 as *mut u8;
            assert_eq!(
                getaddrinfo(name.as_ptr(), std::ptr::null(), std::ptr::null(), &mut res),
                WSAHOST_NOT_FOUND as i32
            );
            assert!(res.is_null());
            assert_eq!(
                GetAddrInfoW(
                    w("x").as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &mut res
                ),
                WSAHOST_NOT_FOUND as i32
            );
            let mut h = [0u8; 16];
            assert_eq!(gethostname(h.as_mut_ptr(), 16), 0);
            assert_eq!(&h[..5], b"xbox\0");
            closesocket(s);
        }
    }

    #[test]
    fn byte_order_and_addresses() {
        unsafe {
            assert_eq!(htons(0x1234), 0x3412);
            assert_eq!(ntohs(0x3412), 0x1234);
            assert_eq!(htonl(0x01020304), 0x04030201);
            assert_eq!(ntohl(htonl(0xDEADBEEF)), 0xDEADBEEF);
            assert_eq!(inet_addr(b"1.2.3.4\0".as_ptr()), 0x04030201);
            assert_eq!(inet_addr(b"127.1\0".as_ptr()), 0x0100007F);
            assert_eq!(inet_addr(b"0x7f.0.0.1\0".as_ptr()), 0x0100007F);
            assert_eq!(inet_addr(b"256.1.1.1\0".as_ptr()), 0xFFFF_FFFF);
            assert_eq!(inet_addr(b"abc\0".as_ptr()), 0xFFFF_FFFF);
            let p = inet_ntoa(0x04030201);
            assert_eq!(crate::util::cstr(p), "1.2.3.4");
            let mut d = [0u8; 16];
            assert_eq!(
                inet_pton(AF_INET, b"10.0.0.255\0".as_ptr(), d.as_mut_ptr()),
                1
            );
            assert_eq!(&d[..4], &[10, 0, 0, 255]);
            assert_eq!(inet_pton(AF_INET, b"10.0.0\0".as_ptr(), d.as_mut_ptr()), 0);
            assert_eq!(inet_pton(AF_INET6, b"::1\0".as_ptr(), d.as_mut_ptr()), 1);
            assert_eq!(d[15], 1);
            let mut out = [0u8; 32];
            assert!(!inet_ntop(AF_INET6, d.as_ptr(), out.as_mut_ptr(), 32).is_null());
            assert_eq!(crate::util::cstr(out.as_ptr()), "::1");
            let mut wout = [0u16; 32];
            assert!(!InetNtopW(AF_INET, [8u8, 8, 4, 4].as_ptr(), wout.as_mut_ptr(), 32).is_null());
            assert_eq!(wstr(wout.as_ptr()), "8.8.4.4");
        }
    }

    fn components(buf_mode: bool, bufs: &mut [Vec<u16>; 6]) -> [u8; 104] {
        let mut c = [0u8; 104];
        c[..4].copy_from_slice(&104u32.to_le_bytes());
        let offs = [(8, 16), (24, 32), (40, 48), (56, 64), (72, 80), (88, 96)];
        for (i, (po, lo)) in offs.iter().enumerate() {
            if buf_mode {
                c[*po..*po + 8].copy_from_slice(&(bufs[i].as_mut_ptr() as u64).to_le_bytes());
                c[*lo..*lo + 4].copy_from_slice(&(bufs[i].len() as u32).to_le_bytes());
            } else {
                c[*lo..*lo + 4].copy_from_slice(&1u32.to_le_bytes());
            }
        }
        c
    }

    #[test]
    fn crack_url_source_pointer_mode() {
        setup();
        let url = w("https://user:pw@example.com:8443/a/b.php?x=1#f");
        let mut bufs: [Vec<u16>; 6] = Default::default();
        let mut c = components(false, &mut bufs);
        unsafe {
            assert_eq!(WinHttpCrackUrl(url.as_ptr(), 0, 0, c.as_mut_ptr()), 1);
            let rd_ptr =
                |o: usize| u64::from_le_bytes(c[o..o + 8].try_into().unwrap()) as *const u16;
            let rd_len = |o: usize| u32::from_le_bytes(c[o..o + 4].try_into().unwrap()) as usize;
            assert_eq!(crate::util::wstr_n(rd_ptr(8), rd_len(16)), "https");
            assert_eq!(u32::from_le_bytes(c[20..24].try_into().unwrap()), 2);
            assert_eq!(crate::util::wstr_n(rd_ptr(24), rd_len(32)), "example.com");
            assert_eq!(u16::from_le_bytes(c[36..38].try_into().unwrap()), 8443);
            assert_eq!(crate::util::wstr_n(rd_ptr(40), rd_len(48)), "user");
            assert_eq!(crate::util::wstr_n(rd_ptr(56), rd_len(64)), "pw");
            assert_eq!(crate::util::wstr_n(rd_ptr(72), rd_len(80)), "/a/b.php");
            assert_eq!(crate::util::wstr_n(rd_ptr(88), rd_len(96)), "?x=1#f");
            assert_eq!(rd_ptr(24), url.as_ptr().add(16));
        }
    }

    #[test]
    fn crack_url_buffer_mode_and_errors() {
        setup();
        let url = w("http://localhost/");
        let mut bufs: [Vec<u16>; 6] = std::array::from_fn(|_| vec![0xFFFFu16; 64]);
        let mut c = components(true, &mut bufs);
        unsafe {
            assert_eq!(
                WinHttpCrackUrl(url.as_ptr(), url.len() as u32 - 1, 0, c.as_mut_ptr()),
                1
            );
            assert_eq!(wstr(bufs[0].as_ptr()), "http");
            assert_eq!(wstr(bufs[1].as_ptr()), "localhost");
            assert_eq!(wstr(bufs[4].as_ptr()), "/");
            assert_eq!(u16::from_le_bytes(c[36..38].try_into().unwrap()), 80);
            assert_eq!(u32::from_le_bytes(c[32..36].try_into().unwrap()), 9);
            assert_eq!(u32::from_le_bytes(c[16..20].try_into().unwrap()), 4);
            assert_eq!(u32::from_le_bytes(c[48..52].try_into().unwrap()), 0);

            // Too-small host buffer: ERROR_INSUFFICIENT_BUFFER with required length.
            let mut small: [Vec<u16>; 6] = std::array::from_fn(|_| vec![0u16; 64]);
            small[1] = vec![0u16; 3];
            let mut c2 = components(true, &mut small);
            assert_eq!(WinHttpCrackUrl(url.as_ptr(), 0, 0, c2.as_mut_ptr()), 0);
            assert_eq!(teb::last_error(), ERROR_INSUFFICIENT_BUFFER);
            assert_eq!(u32::from_le_bytes(c2[32..36].try_into().unwrap()), 10);

            let bad = w("ftp://x/");
            let mut c3 = components(false, &mut Default::default());
            assert_eq!(WinHttpCrackUrl(bad.as_ptr(), 0, 0, c3.as_mut_ptr()), 0);
            assert_eq!(teb::last_error(), ERROR_WINHTTP_UNRECOGNIZED_SCHEME);
            let bad = w("http://");
            assert_eq!(WinHttpCrackUrl(bad.as_ptr(), 0, 0, c3.as_mut_ptr()), 0);
            assert_eq!(teb::last_error(), ERROR_WINHTTP_INVALID_URL);
            c3[0] = 60;
            assert_eq!(WinHttpCrackUrl(url.as_ptr(), 0, 0, c3.as_mut_ptr()), 0);
            assert_eq!(teb::last_error(), ERROR_INVALID_PARAMETER);
        }
    }

    #[test]
    fn crack_default_ports_and_ipv6() {
        let c = crack(&w("https://example.com")[..19]).unwrap();
        assert_eq!((c.port, c.n_scheme, c.path.0 == c.path.1), (443, 2, true));
        let u: Vec<u16> = "http://[::1]:81/p".encode_utf16().collect();
        let c = crack(&u).unwrap();
        assert_eq!(c.port, 81);
        assert_eq!(String::from_utf16(&u[c.host.0..c.host.1]).unwrap(), "[::1]");
        assert!(crack(&"http://h:99999/".encode_utf16().collect::<Vec<_>>()).is_err());
    }

    #[test]
    fn winhttp_sync_flow() {
        setup();
        unsafe {
            let ses = WinHttpOpen(
                w("agent").as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
                0,
            );
            let con = WinHttpConnect(ses, w("example.com").as_ptr(), 443, 0);
            let req = WinHttpOpenRequest(
                con,
                w("GET").as_ptr(),
                w("/").as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0,
            );
            assert!(ses != 0 && con != 0 && req != 0 && ses != con && con != req);
            assert_eq!(WinHttpConnect(req, w("x").as_ptr(), 80, 0), 0);
            assert_eq!(WinHttpSetTimeouts(ses, 1000, 1000, 1000, 1000), 1);
            assert_eq!(
                WinHttpAddRequestHeaders(req, w("A: b").as_ptr(), u32::MAX, 0),
                1
            );
            let t = 5000u32.to_le_bytes();
            assert_eq!(WinHttpSetOption(req, 3, t.as_ptr(), 4), 1);
            let mut o = [0u8; 4];
            let mut l = 4u32;
            assert_eq!(WinHttpQueryOption(req, 3, o.as_mut_ptr(), &mut l), 1);
            assert_eq!(o, t);
            assert_eq!(WinHttpQueryOption(req, 9999, o.as_mut_ptr(), &mut l), 0);
            assert_eq!(teb::last_error(), ERROR_WINHTTP_INVALID_OPTION);
            assert_eq!(
                WinHttpSendRequest(req, std::ptr::null(), 0, std::ptr::null(), 0, 0, 0),
                0
            );
            assert_eq!(teb::last_error(), ERROR_WINHTTP_CANNOT_CONNECT);
            assert_eq!(WinHttpReceiveResponse(req, 0), 0);
            assert_eq!(teb::last_error(), ERROR_WINHTTP_INCORRECT_HANDLE_STATE);
            assert_eq!(WinHttpSetStatusCallback(ses, 0x1234, 0xFFFF_FFFF, 0), 0);
            assert_eq!(WinHttpSetStatusCallback(ses, 0, 0, 0), 0x1234);
            assert_eq!(WinHttpCloseHandle(ses), 1);
            assert_eq!(WinHttpCloseHandle(req), 0); // children closed with the session
            assert_eq!(
                WinHttpSetStatusCallback(ses, 0, 0, 0),
                WINHTTP_INVALID_STATUS_CALLBACK
            );
        }
    }

    static CB_LOG: Mutex<Vec<(u32, usize, u32, u32)>> = Mutex::new(Vec::new());
    guest_fn! {
        fn test_cb(_h: u64, ctx: usize, status: u32, info: *const u8, len: u32) {
            let (res, err) = if len == 16 && !info.is_null() {
                unsafe { ((info as *const u64).read_unaligned() as u32, (info.add(8) as *const u32).read_unaligned()) }
            } else {
                (0, 0)
            };
            lock(&CB_LOG).push((status, ctx, res, err));
            // The callback runs on a thread that has a valid TEB.
            assert!(teb::current_thread_id() != 0);
        }
    }

    #[test]
    fn winhttp_async_reports_through_callback() {
        setup();
        unsafe {
            let ses = WinHttpOpen(
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null(),
                WINHTTP_FLAG_ASYNC,
            );
            WinHttpSetStatusCallback(ses, test_cb as *const () as usize, 0xFFFF_FFFF, 0);
            let con = WinHttpConnect(ses, w("example.com").as_ptr(), 80, 0);
            let req = WinHttpOpenRequest(
                con,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0,
            );
            assert_eq!(
                WinHttpSendRequest(req, std::ptr::null(), 0, std::ptr::null(), 0, 0, 0xABCD),
                1
            );
            for _ in 0..200 {
                if lock(&CB_LOG).iter().any(|e| e.0 == STATUS_REQUEST_ERROR) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            let log = lock(&CB_LOG).clone();
            assert!(log.contains(&(
                STATUS_REQUEST_ERROR,
                0xABCD,
                WINHTTP_API_SEND_REQUEST as u32,
                ERROR_WINHTTP_CANNOT_CONNECT
            )));
            WinHttpCloseHandle(ses);
        }
    }

    #[test]
    fn cert_store_is_empty_and_media_foundation_stubs() {
        setup();
        unsafe {
            let st = CertOpenSystemStoreW(0, w("ROOT").as_ptr());
            assert_ne!(st, 0);
            assert_eq!(CertEnumCertificatesInStore(st, 0), 0);
            assert_eq!(teb::last_error(), CRYPT_E_NOT_FOUND);
            assert_eq!(CertFindChainInStore(st, 0, 0, 0, std::ptr::null(), 0), 0);
            assert_eq!(CertCloseStore(st, 0), 1);
            assert_eq!(MFStartup(0x20070, 0), S_OK);
            let mut out = 7usize;
            assert_eq!(MFCreateAttributes(&mut out, 1), E_NOTIMPL);
            assert_eq!(out, 0);
            assert_eq!(
                MFCreateSourceReaderFromMediaSource(0, 0, &mut out),
                E_NOTIMPL
            );
            assert_eq!(MFShutdown(), S_OK);
            assert!(MFGetSystemTime() > 0);
        }
    }
}
