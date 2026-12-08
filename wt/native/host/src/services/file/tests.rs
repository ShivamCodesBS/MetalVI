//! Unit tests for the file family. Run with `cargo test file`.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::find::*;
use super::iocp::*;
use super::ops::*;
use super::time::*;
use super::*;
use crate::handles::{self, CloseHandle, INVALID_HANDLE_VALUE, KObject};

fn game_dir() -> PathBuf {
    crate::module::test_game_dir().to_path_buf()
}

/// Process-wide setup (shared fixture) plus this test thread's TEB.
fn setup() {
    crate::module::test_game_dir();
    unsafe { teb::setup_thread() };
}

fn w(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn le() -> u32 {
    teb::last_error()
}

const RW: u32 = GENERIC_READ | GENERIC_WRITE;

unsafe fn open(path: &str, access: u32, disp: u32, flags: u32) -> u64 {
    unsafe { CreateFileW(w(path).as_ptr(), access, 0, 0, disp, flags, 0) }
}

unsafe fn write_all(h: u64, data: &[u8]) {
    let mut n = 0u32;
    assert_eq!(
        unsafe {
            WriteFile(
                h,
                data.as_ptr(),
                data.len() as u32,
                &mut n,
                std::ptr::null_mut(),
            )
        },
        1
    );
    assert_eq!(n as usize, data.len());
}

unsafe fn read_n(h: u64, n: usize) -> Vec<u8> {
    let mut buf = vec![0u8; n];
    let mut got = 0u32;
    assert_eq!(
        unsafe {
            ReadFile(
                h,
                buf.as_mut_ptr(),
                n as u32,
                &mut got,
                std::ptr::null_mut(),
            )
        },
        1
    );
    buf.truncate(got as usize);
    buf
}

unsafe fn size_of_handle(h: u64) -> i64 {
    let mut s = 0i64;
    assert_eq!(unsafe { GetFileSizeEx(h, &mut s) }, 1);
    s
}

fn new_ov(offset: u64, event: u64) -> Box<Overlapped> {
    Box::new(Overlapped {
        internal: 0,
        internal_high: 0,
        offset: offset as u32,
        offset_high: (offset >> 32) as u32,
        h_event: event,
    })
}

/// A manual-reset event for the tests (the real one belongs to the sync family).
struct TestEvent(AtomicBool);
impl KObject for TestEvent {
    fn type_name(&self) -> &'static str {
        "TestEvent"
    }
    fn waitable(&self) -> bool {
        true
    }
    fn is_signaled(&self, _tid: u32) -> bool {
        self.0.load(Ordering::SeqCst)
    }
    fn set_signaled(&self) -> bool {
        handles::signal_state_change(|| self.0.store(true, Ordering::SeqCst));
        true
    }
    fn reset_signaled(&self) -> bool {
        handles::signal_state_change(|| self.0.store(false, Ordering::SeqCst));
        true
    }
}

#[test]
fn file_create_read_write_seek_roundtrip() {
    setup();
    unsafe {
        let h = open("T:\\rt.bin", RW, CREATE_ALWAYS, 0);
        assert_ne!(h, INVALID_HANDLE_VALUE);
        assert_eq!(le(), 0);
        write_all(h, b"hello world");
        assert_eq!(SetFilePointer(h, 0, std::ptr::null_mut(), FILE_BEGIN), 0);
        assert_eq!(read_n(h, 5), b"hello");
        let mut np = 0i64;
        assert_eq!(SetFilePointerEx(h, -5, &mut np, FILE_END), 1);
        assert_eq!(np, 6);
        assert_eq!(read_n(h, 100), b"world");
        // Synchronous read at EOF: TRUE with zero bytes.
        assert_eq!(read_n(h, 10), b"");
        assert_eq!(size_of_handle(h), 11);
        assert_eq!(SetFilePointer(h, -3, std::ptr::null_mut(), FILE_CURRENT), 8);
        assert_eq!(
            SetFilePointer(h, -100, std::ptr::null_mut(), FILE_CURRENT),
            u32::MAX
        );
        assert_eq!(le(), err::NEGATIVE_SEEK);
        assert_eq!(SetFilePointer(h, 4, std::ptr::null_mut(), FILE_BEGIN), 4);
        assert_eq!(SetEndOfFile(h), 1);
        assert_eq!(size_of_handle(h), 4);
        assert_eq!(FlushFileBuffers(h), 1);
        // Explicit OVERLAPPED offset on a synchronous handle.
        let mut ov = new_ov(1, 0);
        let mut buf = [0u8; 2];
        let mut got = 0;
        assert_eq!(ReadFile(h, buf.as_mut_ptr(), 2, &mut got, &mut *ov), 1);
        assert_eq!(&buf, b"el");
        assert_eq!((ov.internal, ov.internal_high), (0, 2));
        // ...and at EOF it reports ERROR_HANDLE_EOF.
        let mut ov = new_ov(10, 0);
        assert_eq!(ReadFile(h, buf.as_mut_ptr(), 2, &mut got, &mut *ov), 0);
        assert_eq!(le(), err::HANDLE_EOF);
        assert_eq!(CloseHandle(h), 1);

        let h = open("T:\\rt.bin", RW, CREATE_ALWAYS, 0);
        assert_eq!(le(), err::ALREADY_EXISTS);
        assert_eq!(size_of_handle(h), 0);
        let mut info: ByHandleFileInformation = std::mem::zeroed();
        assert_eq!(GetFileInformationByHandle(h, &mut info), 1);
        assert_eq!(info.attributes & FILE_ATTRIBUTE_DIRECTORY, 0);
        assert_eq!(info.links, 1);
        CloseHandle(h);
        assert_eq!(
            ReadFile(h, buf.as_mut_ptr(), 1, &mut got, std::ptr::null_mut()),
            0
        );
        assert_eq!(le(), err::INVALID_HANDLE);
    }
}

#[test]
fn file_dispositions_and_errors() {
    setup();
    unsafe {
        let p = "T:\\disp.txt";
        let h = open(p, GENERIC_WRITE, CREATE_NEW, 0);
        assert_ne!(h, INVALID_HANDLE_VALUE);
        assert_eq!(le(), 0);
        write_all(h, b"abc");
        // Write-only handle cannot read.
        let mut b = [0u8; 1];
        let mut n = 0;
        assert_eq!(
            ReadFile(h, b.as_mut_ptr(), 1, &mut n, std::ptr::null_mut()),
            0
        );
        assert_eq!(le(), err::ACCESS_DENIED);
        CloseHandle(h);

        assert_eq!(open(p, GENERIC_WRITE, CREATE_NEW, 0), INVALID_HANDLE_VALUE);
        assert_eq!(le(), err::FILE_EXISTS);
        assert_eq!(
            open("T:\\missing.txt", GENERIC_READ, OPEN_EXISTING, 0),
            INVALID_HANDLE_VALUE
        );
        assert_eq!(le(), err::FILE_NOT_FOUND);
        assert_eq!(
            open("T:\\nodir\\missing.txt", GENERIC_READ, OPEN_EXISTING, 0),
            INVALID_HANDLE_VALUE
        );
        assert_eq!(le(), err::PATH_NOT_FOUND);
        assert_eq!(
            open("T:\\nodir\\new.txt", RW, CREATE_ALWAYS, 0),
            INVALID_HANDLE_VALUE
        );
        assert_eq!(le(), err::PATH_NOT_FOUND);
        assert_eq!(open(p, GENERIC_READ, 0, 0), INVALID_HANDLE_VALUE);
        assert_eq!(le(), err::INVALID_PARAMETER);
        assert_eq!(
            open(p, GENERIC_READ, TRUNCATE_EXISTING, 0),
            INVALID_HANDLE_VALUE
        );
        assert_eq!(le(), err::INVALID_PARAMETER);

        let h = open(p, GENERIC_READ, OPEN_ALWAYS, 0);
        assert_eq!(le(), err::ALREADY_EXISTS);
        assert_eq!(size_of_handle(h), 3);
        assert_eq!(
            WriteFile(h, b"x".as_ptr(), 1, &mut n, std::ptr::null_mut()),
            0
        );
        assert_eq!(le(), err::ACCESS_DENIED);
        CloseHandle(h);
        let h = open("T:\\disp_new.txt", GENERIC_READ, OPEN_ALWAYS, 0);
        assert_ne!(h, INVALID_HANDLE_VALUE);
        assert_eq!(le(), 0);
        CloseHandle(h);
        let h = open(p, GENERIC_WRITE, TRUNCATE_EXISTING, 0);
        assert_ne!(h, INVALID_HANDLE_VALUE);
        assert_eq!(size_of_handle(h), 0);
        CloseHandle(h);
        // CreateFile2 and CreateFileA share the same core.
        let h = CreateFile2(
            w(p).as_ptr(),
            GENERIC_READ,
            0,
            OPEN_EXISTING,
            std::ptr::null(),
        );
        assert_ne!(h, INVALID_HANDLE_VALUE);
        CloseHandle(h);
        let h = CreateFileA(
            c"T:\\disp.txt".as_ptr() as *const u8,
            GENERIC_READ,
            0,
            0,
            OPEN_EXISTING,
            0,
            0,
        );
        assert_ne!(h, INVALID_HANDLE_VALUE);
        CloseHandle(h);

        // Directories need FILE_FLAG_BACKUP_SEMANTICS.
        assert_eq!(
            open("T:\\", GENERIC_READ, OPEN_EXISTING, 0),
            INVALID_HANDLE_VALUE
        );
        assert_eq!(le(), err::ACCESS_DENIED);
        let d = open(
            "T:\\",
            GENERIC_READ,
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS,
        );
        assert_ne!(d, INVALID_HANDLE_VALUE);
        let mut info: ByHandleFileInformation = std::mem::zeroed();
        assert_eq!(GetFileInformationByHandle(d, &mut info), 1);
        assert_ne!(info.attributes & FILE_ATTRIBUTE_DIRECTORY, 0);
        CloseHandle(d);

        // Delete on close.
        let h = open("T:\\doc.tmp", RW, CREATE_NEW, FILE_FLAG_DELETE_ON_CLOSE);
        assert_ne!(h, INVALID_HANDLE_VALUE);
        assert_ne!(
            GetFileAttributesW(w("T:\\doc.tmp").as_ptr()),
            INVALID_FILE_ATTRIBUTES
        );
        CloseHandle(h);
        assert_eq!(
            GetFileAttributesW(w("T:\\doc.tmp").as_ptr()),
            INVALID_FILE_ATTRIBUTES
        );

        // Special names.
        let h = open("NUL", RW, OPEN_EXISTING, 0);
        assert_ne!(h, INVALID_HANDLE_VALUE);
        write_all(h, b"discarded");
        assert_eq!(read_n(h, 4), b"");
        CloseHandle(h);
        assert_eq!(
            open("\\\\.\\pipe\\x", RW, OPEN_EXISTING, 0),
            INVALID_HANDLE_VALUE
        );
        assert_eq!(le(), err::NOT_SUPPORTED);
    }
}

#[test]
fn file_game_folder_stays_pristine() {
    setup();
    unsafe {
        let p = "G:\\data\\archive.rpf";
        let h = open(p, GENERIC_READ, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN);
        assert_ne!(h, INVALID_HANDLE_VALUE);
        assert_eq!(read_n(h, 8), b"pristine");
        CloseHandle(h);
        for (acc, disp) in [
            (GENERIC_WRITE, OPEN_EXISTING),
            (RW, OPEN_ALWAYS),
            (GENERIC_WRITE, TRUNCATE_EXISTING),
            (GENERIC_ALL, OPEN_EXISTING),
        ] {
            assert_eq!(open(p, acc, disp, 0), INVALID_HANDLE_VALUE);
            assert_eq!(le(), err::ACCESS_DENIED);
        }
        assert_eq!(
            open("G:\\data\\new.bin", GENERIC_WRITE, CREATE_NEW, 0),
            INVALID_HANDLE_VALUE
        );
        assert_eq!(le(), err::ACCESS_DENIED);
        assert_eq!(
            open("G:\\data\\new.bin", GENERIC_READ, OPEN_ALWAYS, 0),
            INVALID_HANDLE_VALUE
        );
        assert_eq!(le(), err::ACCESS_DENIED);
        assert_eq!(DeleteFileW(w(p).as_ptr()), 0);
        assert_eq!(le(), err::ACCESS_DENIED);
        assert_eq!(CreateDirectoryW(w("G:\\newdir").as_ptr(), 0), 0);
        assert_eq!(le(), err::ACCESS_DENIED);
        assert_eq!(
            SetFileAttributesW(w(p).as_ptr(), FILE_ATTRIBUTE_READONLY),
            0
        );
        assert_eq!(
            MoveFileExW(w(p).as_ptr(), w("T:\\stolen.rpf").as_ptr(), 0),
            0
        );
        assert_eq!(le(), err::ACCESS_DENIED);
        assert_eq!(
            CreateHardLinkW(w("T:\\hl.rpf").as_ptr(), w(p).as_ptr(), 0),
            0
        );
        assert_eq!(le(), err::ACCESS_DENIED);
        // A symlink under T:\ may point at game data, but cannot be used to write it.
        assert_eq!(
            CreateSymbolicLinkW(w("T:\\link.rpf").as_ptr(), w(p).as_ptr(), 0),
            1
        );
        let h = open("T:\\link.rpf", GENERIC_READ, OPEN_EXISTING, 0);
        assert_eq!(read_n(h, 8), b"pristine");
        CloseHandle(h);
        assert_eq!(
            open("T:\\link.rpf", GENERIC_WRITE, OPEN_EXISTING, 0),
            INVALID_HANDLE_VALUE
        );
        assert_eq!(le(), err::ACCESS_DENIED);
        // Copying out is fine.
        assert_eq!(
            CopyFile2(w(p).as_ptr(), w("T:\\copy.rpf").as_ptr(), std::ptr::null()),
            0
        );
        assert_eq!(
            std::fs::read(paths::to_host("T:\\copy.rpf")).unwrap(),
            b"pristine game data"
        );
        // The state directory inside the game folder is writable.
        let h = open("G:\\xhost-state\\T\\ok.bin", RW, CREATE_ALWAYS, 0);
        assert_ne!(h, INVALID_HANDLE_VALUE);
        CloseHandle(h);
        assert_eq!(
            std::fs::read(game_dir().join("data/archive.rpf")).unwrap(),
            b"pristine game data"
        );
    }
}

#[test]
fn file_offsets_beyond_4gib_on_sparse_file() {
    setup();
    unsafe {
        let h = open("T:\\sparse.bin", RW, CREATE_ALWAYS, FILE_FLAG_RANDOM_ACCESS);
        let far: i64 = 5 << 30;
        let mut np = 0;
        assert_eq!(SetFilePointerEx(h, far, &mut np, FILE_BEGIN), 1);
        assert_eq!(np, far);
        write_all(h, b"tail");
        assert_eq!(size_of_handle(h), far + 4);
        // SetFilePointer with a high part.
        let mut high: i32 = (far >> 32) as i32;
        assert_eq!(
            SetFilePointer(h, far as i32 + 1, &mut high, FILE_BEGIN),
            (far + 1) as u32
        );
        assert_eq!(high, 1);
        assert_eq!(read_n(h, 3), b"ail");
        // OVERLAPPED offset above 4 GiB on a synchronous handle.
        let mut ov = new_ov(far as u64 + 2, 0);
        let mut buf = [0u8; 2];
        let mut got = 0;
        assert_eq!(ReadFile(h, buf.as_mut_ptr(), 2, &mut got, &mut *ov), 1);
        assert_eq!(&buf, b"il");
        // The hole reads as zeros.
        let mut ov = new_ov(3 << 30, 0);
        let mut buf = [1u8; 16];
        assert_eq!(ReadFile(h, buf.as_mut_ptr(), 16, &mut got, &mut *ov), 1);
        assert_eq!(buf, [0u8; 16]);
        let mut info: ByHandleFileInformation = std::mem::zeroed();
        GetFileInformationByHandle(h, &mut info);
        assert_eq!(
            ((info.size_high as u64) << 32) | info.size_low as u64,
            far as u64 + 4
        );
        CloseHandle(h);
        assert_eq!(DeleteFileW(w("T:\\sparse.bin").as_ptr()), 1);
    }
}

#[test]
fn file_overlapped_with_event() {
    setup();
    unsafe {
        let h = open(
            "T:\\ovl.bin",
            RW,
            CREATE_ALWAYS,
            FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING,
        );
        assert_ne!(h, INVALID_HANDLE_VALUE);
        let ev_obj = Arc::new(TestEvent(AtomicBool::new(true)));
        let ev = handles::insert(ev_obj.clone());

        let data = b"0123456789abcdef";
        let mut ov = new_ov(0, ev);
        assert_eq!(
            WriteFile(
                h,
                data.as_ptr(),
                data.len() as u32,
                std::ptr::null_mut(),
                &mut *ov
            ),
            0
        );
        assert_eq!(le(), err::IO_PENDING);
        let mut n = 0;
        assert_eq!(GetOverlappedResult(h, &mut *ov, &mut n, 1), 1);
        assert_eq!(n, 16);
        assert!(ev_obj.0.load(Ordering::SeqCst));

        let mut buf = [0u8; 8];
        let mut ov = new_ov(4, ev);
        assert_eq!(
            ReadFile(h, buf.as_mut_ptr(), 8, std::ptr::null_mut(), &mut *ov),
            0
        );
        assert_eq!(le(), err::IO_PENDING);
        let e: Arc<dyn KObject> = ev_obj.clone();
        assert_eq!(handles::wait(&[e], false, 5000), handles::WAIT_OBJECT_0);
        assert_eq!(super::ov_status(&*ov), nt::SUCCESS);
        assert_eq!(ov.internal_high, 8);
        assert_eq!(&buf, b"456789ab");
        assert_eq!(GetOverlappedResultEx(h, &mut *ov, &mut n, 0, 0), 1);
        assert_eq!(n, 8);

        // Read at EOF on an overlapped handle.
        let mut ov = new_ov(100, ev);
        assert_eq!(
            ReadFile(h, buf.as_mut_ptr(), 8, std::ptr::null_mut(), &mut *ov),
            0
        );
        assert_eq!(le(), err::HANDLE_EOF);
        assert_eq!(GetOverlappedResult(h, &mut *ov, &mut n, 1), 0);
        assert_eq!(le(), err::HANDLE_EOF);
        assert_eq!(n, 0);

        // A still-pending OVERLAPPED polls as ERROR_IO_INCOMPLETE / times out.
        let mut fake = new_ov(0, 0);
        fake.internal = nt::PENDING as u64;
        assert_eq!(GetOverlappedResult(h, &mut *fake, &mut n, 0), 0);
        assert_eq!(le(), err::IO_INCOMPLETE);
        assert_eq!(GetOverlappedResultEx(h, &mut *fake, &mut n, 20, 0), 0);
        assert_eq!(le(), err::WAIT_TIMEOUT);

        // Overlapped handles require an OVERLAPPED.
        let mut got = 0;
        assert_eq!(
            ReadFile(h, buf.as_mut_ptr(), 8, &mut got, std::ptr::null_mut()),
            0
        );
        assert_eq!(le(), err::INVALID_PARAMETER);
        CloseHandle(h);
        CloseHandle(ev);
    }
}

#[test]
fn file_overlapped_with_completion_port() {
    setup();
    unsafe {
        let h = open("T:\\iocp.bin", RW, CREATE_ALWAYS, FILE_FLAG_OVERLAPPED);
        let port = CreateIoCompletionPort(INVALID_HANDLE_VALUE, 0, 0, 0);
        assert_ne!(port, 0);
        assert_eq!(CreateIoCompletionPort(h, port, 42, 0), port);
        assert_eq!(CreateIoCompletionPort(h, port, 43, 0), 0);
        assert_eq!(le(), err::INVALID_PARAMETER);

        let data = [7u8; 4096];
        let mut ov = new_ov(0, 0);
        assert_eq!(
            WriteFile(h, data.as_ptr(), 4096, std::ptr::null_mut(), &mut *ov),
            0
        );
        assert_eq!(le(), err::IO_PENDING);
        let (mut n, mut key, mut ovp) = (0u32, 0u64, 0u64);
        assert_eq!(
            GetQueuedCompletionStatus(port, &mut n, &mut key, &mut ovp, handles::INFINITE),
            1
        );
        assert_eq!((n, key, ovp), (4096, 42, &*ov as *const _ as u64));

        let mut buf = [0u8; 100];
        let mut ov2 = new_ov(4000, 0);
        assert_eq!(
            ReadFile(h, buf.as_mut_ptr(), 100, std::ptr::null_mut(), &mut *ov2),
            0
        );
        let mut ents: [OverlappedEntry; 4] = std::mem::zeroed();
        let mut removed = 0;
        assert_eq!(
            GetQueuedCompletionStatusEx(port, ents.as_mut_ptr(), 4, &mut removed, 5000, 0),
            1
        );
        assert_eq!(removed, 1);
        assert_eq!((ents[0].key, ents[0].bytes, ents[0].internal), (42, 96, 0));
        assert_eq!(buf[..96], [7u8; 96]);

        // Low bit set on hEvent: no completion packet.
        let ev_obj = Arc::new(TestEvent(AtomicBool::new(false)));
        let ev = handles::insert(ev_obj.clone());
        let mut ov3 = new_ov(0, ev | 1);
        assert_eq!(
            ReadFile(h, buf.as_mut_ptr(), 10, std::ptr::null_mut(), &mut *ov3),
            0
        );
        assert_eq!(GetOverlappedResult(h, &mut *ov3, &mut n, 1), 1);
        assert_eq!(n, 10);
        assert!(ev_obj.0.load(Ordering::SeqCst));
        ovp = 1;
        assert_eq!(
            GetQueuedCompletionStatus(port, &mut n, &mut key, &mut ovp, 50),
            0
        );
        assert_eq!(le(), err::WAIT_TIMEOUT);
        assert_eq!(ovp, 0);

        // Posted packets.
        assert_eq!(PostQueuedCompletionStatus(port, 5, 9, 0x1234), 1);
        assert_eq!(
            GetQueuedCompletionStatus(port, &mut n, &mut key, &mut ovp, 0),
            1
        );
        assert_eq!((n, key, ovp), (5, 9, 0x1234));

        // Closing the port wakes a blocked getter with ERROR_ABANDONED_WAIT_0.
        let waiter = std::thread::spawn(move || {
            teb::setup_thread();
            let (mut n, mut key, mut ovp) = (0u32, 0u64, 0u64);
            let r = GetQueuedCompletionStatus(port, &mut n, &mut key, &mut ovp, handles::INFINITE);
            (r, teb::last_error(), ovp)
        });
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert_eq!(CloseHandle(port), 1);
        assert_eq!(waiter.join().unwrap(), (0, err::ABANDONED_WAIT_0, 0));
        assert_eq!(
            GetQueuedCompletionStatus(port, &mut n, &mut key, &mut ovp, 0),
            0
        );
        assert_eq!(le(), err::INVALID_HANDLE);
        CloseHandle(h);
        CloseHandle(ev);
    }
}

fn find_all(pattern: &str, op: u32) -> Result<Vec<(String, u32, u64)>, u32> {
    unsafe {
        let mut d: FindDataW = std::mem::zeroed();
        let h = FindFirstFileExW(w(pattern).as_ptr(), 1, &mut d, op, 0, 0);
        if h == INVALID_HANDLE_VALUE {
            return Err(le());
        }
        let mut out = Vec::new();
        loop {
            let len = d.file_name.iter().position(|&c| c == 0).unwrap();
            let size = ((d.size_high as u64) << 32) | d.size_low as u64;
            out.push((
                String::from_utf16_lossy(&d.file_name[..len]),
                d.attributes,
                size,
            ));
            if FindNextFileW(h, &mut d) == 0 {
                assert_eq!(le(), err::NO_MORE_FILES);
                break;
            }
        }
        assert_eq!(FindClose(h), 1);
        assert_eq!(FindClose(h), 0);
        Ok(out)
    }
}

fn names(v: &[(String, u32, u64)]) -> Vec<&str> {
    v.iter().map(|e| e.0.as_str()).collect()
}

#[test]
fn file_find_enumeration_with_wildcards() {
    setup();
    let dir = paths::to_host("T:\\find");
    std::fs::create_dir_all(dir.join("Sub")).unwrap();
    for (n, c) in [
        ("b.txt", "bb"),
        ("A.txt", "a"),
        ("c.dat", "ccc"),
        ("noext", ""),
    ] {
        std::fs::write(dir.join(n), c).unwrap();
    }
    let all = find_all("T:\\find\\*", 0).unwrap();
    assert_eq!(
        names(&all),
        [".", "..", "A.txt", "b.txt", "c.dat", "noext", "Sub"]
    );
    let sub = all.iter().find(|e| e.0 == "Sub").unwrap();
    assert_ne!(sub.1 & FILE_ATTRIBUTE_DIRECTORY, 0);
    assert_eq!(all.iter().find(|e| e.0 == "c.dat").unwrap().2, 3);
    assert_eq!(
        names(&find_all("T:\\find\\*.TXT", 0).unwrap()),
        ["A.txt", "b.txt"]
    );
    assert_eq!(names(&find_all("T:\\find\\?.dat", 0).unwrap()), ["c.dat"]);
    assert_eq!(find_all("T:\\find\\*.*", 0).unwrap().len(), 7);
    assert_eq!(
        names(&find_all("T:\\find\\*.", 0).unwrap()),
        [".", "..", "noext", "Sub"]
    );
    assert_eq!(names(&find_all("T:\\find\\b.txt", 0).unwrap()), ["b.txt"]);
    assert_eq!(
        names(&find_all("T:/find/*", 1).unwrap()),
        [".", "..", "Sub"]
    );
    // The drive root has no "." / "..".
    assert!(!names(&find_all("T:\\*", 0).unwrap()).contains(&"."));
    assert_eq!(find_all("T:\\find\\*.zip", 0), Err(err::FILE_NOT_FOUND));
    assert_eq!(find_all("T:\\nope\\*", 0), Err(err::PATH_NOT_FOUND));
    assert_eq!(find_all("T:\\find\\", 0), Err(err::FILE_NOT_FOUND));
    unsafe {
        let mut d: FindDataW = std::mem::zeroed();
        assert_ne!(
            FindFirstFileW(w("T:\\find\\noext").as_ptr(), &mut d),
            INVALID_HANDLE_VALUE
        );
    }
    assert!(wildcard_match("*abc*", "xxABCyy"));
    assert!(!wildcard_match("a?c", "ac"));
}

#[test]
fn file_attributes_and_times() {
    setup();
    unsafe {
        let p = w("T:\\attr.txt");
        let h = CreateFileW(
            p.as_ptr(),
            RW,
            0,
            0,
            CREATE_ALWAYS,
            FILE_ATTRIBUTE_ARCHIVE,
            0,
        );
        write_all(h, b"12345");
        assert_eq!(GetFileAttributesW(p.as_ptr()), FILE_ATTRIBUTE_ARCHIVE);
        assert_eq!(
            GetFileAttributesA(c"T:\\attr.txt".as_ptr() as *const u8),
            FILE_ATTRIBUTE_ARCHIVE
        );
        assert_eq!(
            GetFileAttributesW(w("T:\\").as_ptr()),
            FILE_ATTRIBUTE_DIRECTORY
        );
        let mut d: FileAttributeData = std::mem::zeroed();
        assert_eq!(GetFileAttributesExW(p.as_ptr(), 0, &mut d), 1);
        assert_eq!((d.size_high, d.size_low), (0, 5));
        assert_eq!(GetFileAttributesExW(p.as_ptr(), 1, &mut d), 0);
        assert_eq!(le(), err::INVALID_PARAMETER);

        // Times: 2020-06-15 12:34:56.789 UTC.
        let st = SystemTime {
            year: 2020,
            month: 6,
            day_of_week: 0,
            day: 15,
            hour: 12,
            minute: 34,
            second: 56,
            milliseconds: 789,
        };
        let mut t = 0u64;
        assert_eq!(SystemTimeToFileTime(&st, &mut t), 1);
        let c = t - 10_000_000 * 86_400;
        assert_eq!(SetFileTime(h, &c, &t, &t), 1);
        let (mut c2, mut a2, mut w2) = (0u64, 0u64, 0u64);
        assert_eq!(GetFileTime(h, &mut c2, &mut a2, &mut w2), 1);
        assert_eq!((c2, a2, w2), (c, t, t));
        let mut d: FileAttributeData = std::mem::zeroed();
        GetFileAttributesExW(p.as_ptr(), 0, &mut d);
        assert_eq!(((d.write[1] as u64) << 32) | d.write[0] as u64, t);
        CloseHandle(h);

        assert_eq!(SetFileAttributesW(p.as_ptr(), FILE_ATTRIBUTE_READONLY), 1);
        assert_eq!(
            GetFileAttributesW(p.as_ptr()),
            FILE_ATTRIBUTE_ARCHIVE | FILE_ATTRIBUTE_READONLY
        );
        assert_eq!(DeleteFileW(p.as_ptr()), 0);
        assert_eq!(le(), err::ACCESS_DENIED);
        assert_eq!(SetFileAttributesW(p.as_ptr(), FILE_ATTRIBUTE_ARCHIVE), 1);
        assert_eq!(GetFileAttributesW(p.as_ptr()), FILE_ATTRIBUTE_ARCHIVE);
        assert_eq!(DeleteFileW(p.as_ptr()), 1);
        assert_eq!(GetFileAttributesW(p.as_ptr()), INVALID_FILE_ATTRIBUTES);
        assert_eq!(le(), err::FILE_NOT_FOUND);
        assert_eq!(
            GetFileAttributesW(w("T:\\x\\y").as_ptr()),
            INVALID_FILE_ATTRIBUTES
        );
        assert_eq!(le(), err::PATH_NOT_FOUND);
        assert_eq!(DeleteFileW(p.as_ptr()), 0);
        assert_eq!(le(), err::FILE_NOT_FOUND);
    }
}

#[test]
fn file_directory_move_copy_link_ops() {
    setup();
    unsafe {
        let d = w("T:\\ops");
        assert_eq!(CreateDirectoryW(d.as_ptr(), 0), 1);
        assert_eq!(CreateDirectoryW(d.as_ptr(), 0), 0);
        assert_eq!(le(), err::ALREADY_EXISTS);
        assert_eq!(CreateDirectoryW(w("T:\\no\\such").as_ptr(), 0), 0);
        assert_eq!(le(), err::PATH_NOT_FOUND);
        std::fs::write(paths::to_host("T:\\ops\\a.txt"), "A").unwrap();
        std::fs::write(paths::to_host("T:\\ops\\b.txt"), "B").unwrap();
        assert_eq!(RemoveDirectoryW(d.as_ptr()), 0);
        assert_eq!(le(), err::DIR_NOT_EMPTY);
        assert_eq!(RemoveDirectoryW(w("T:\\ops\\a.txt").as_ptr()), 0);
        assert_eq!(le(), err::DIRECTORY);
        assert_eq!(RemoveDirectoryW(w("T:\\").as_ptr()), 0);
        assert_eq!(le(), err::ACCESS_DENIED);

        let (a, b, c) = (
            w("T:\\ops\\a.txt"),
            w("T:\\ops\\b.txt"),
            w("T:\\ops\\c.txt"),
        );
        assert_eq!(MoveFileExW(a.as_ptr(), b.as_ptr(), 0), 0);
        assert_eq!(le(), err::ALREADY_EXISTS);
        assert_eq!(
            MoveFileExW(a.as_ptr(), b.as_ptr(), MOVEFILE_REPLACE_EXISTING_FOR_TESTS),
            1
        );
        assert_eq!(
            std::fs::read_to_string(paths::to_host("T:\\ops\\b.txt")).unwrap(),
            "A"
        );
        assert_eq!(MoveFileExW(a.as_ptr(), c.as_ptr(), 0), 0);
        assert_eq!(le(), err::FILE_NOT_FOUND);
        // Case-only rename on the case-insensitive volume.
        assert_eq!(MoveFileExW(b.as_ptr(), w("T:\\ops\\B.TXT").as_ptr(), 0), 1);

        assert_eq!(CopyFile2(b.as_ptr(), c.as_ptr(), std::ptr::null()), 0);
        assert_eq!(
            std::fs::read_to_string(paths::to_host("T:\\ops\\c.txt")).unwrap(),
            "A"
        );
        let params = CopyFile2Params {
            size: 32,
            copy_flags: 1,
            cancel: std::ptr::null(),
            progress: 0,
            context: 0,
        };
        assert_eq!(
            CopyFile2(b.as_ptr(), c.as_ptr(), &params) as u32,
            0x8007_0050
        );
        assert_eq!(
            CopyFile2(w("T:\\ops\\zz").as_ptr(), c.as_ptr(), std::ptr::null()) as u32,
            0x8007_0002
        );

        assert_eq!(
            CreateHardLinkW(w("T:\\ops\\hard.txt").as_ptr(), c.as_ptr(), 0),
            1
        );
        assert_eq!(
            CreateHardLinkW(w("T:\\ops\\hard.txt").as_ptr(), c.as_ptr(), 0),
            0
        );
        assert_eq!(le(), err::ALREADY_EXISTS);
        assert_eq!(
            CreateSymbolicLinkW(w("T:\\ops\\sym.txt").as_ptr(), w("c.txt").as_ptr(), 0),
            1
        );
        let h = open("T:\\ops\\sym.txt", GENERIC_READ, OPEN_EXISTING, 0);
        assert_eq!(read_n(h, 10), b"A");
        CloseHandle(h);

        for n in ["B.TXT", "c.txt", "hard.txt", "sym.txt"] {
            assert_eq!(DeleteFileW(w(&format!("T:\\ops\\{n}")).as_ptr()), 1, "{n}");
        }
        assert_eq!(RemoveDirectoryW(d.as_ptr()), 1);
        assert_eq!(RemoveDirectoryW(d.as_ptr()), 0);
        assert_eq!(le(), err::FILE_NOT_FOUND);
    }
}

const MOVEFILE_REPLACE_EXISTING_FOR_TESTS: u32 = 1;

#[test]
fn file_paths_volumes_and_time_conversions() {
    setup();
    unsafe {
        let mut buf = [0u16; 8];
        assert_eq!(GetTempPathW(2, buf.as_mut_ptr()), 4);
        assert_eq!(GetTempPathW(8, buf.as_mut_ptr()), 3);
        assert_eq!(String::from_utf16_lossy(&buf[..3]), "T:\\");

        let (mut a, mut b, mut c) = (0u64, 0u64, 0u64);
        assert_eq!(
            GetDiskFreeSpaceExW(w("T:\\").as_ptr(), &mut a, &mut b, &mut c),
            1
        );
        assert!(b > 0 && a <= b && c <= b);
        assert_eq!(
            GetDiskFreeSpaceExW(w("T:\\nowhere").as_ptr(), &mut a, &mut b, &mut c),
            0
        );
        assert_eq!(le(), err::PATH_NOT_FOUND);

        // No modules are loaded in the test binary.
        let mut nb = [0u16; 16];
        assert_eq!(GetModuleFileNameW(0, nb.as_mut_ptr(), 16), 0);
        assert_eq!(le(), err::MOD_NOT_FOUND);

        // FILETIME <-> SYSTEMTIME.
        let mut st = SystemTime::default();
        assert_eq!(FileTimeToSystemTime(&0u64, &mut st), 1);
        assert_eq!(
            st,
            SystemTime {
                year: 1601,
                month: 1,
                day_of_week: 1,
                day: 1,
                ..Default::default()
            }
        );
        let y2k: u64 = 125_911_584_000_000_000;
        assert_eq!(FileTimeToSystemTime(&y2k, &mut st), 1);
        assert_eq!(
            (st.year, st.month, st.day, st.day_of_week, st.hour),
            (2000, 1, 1, 6, 0)
        );
        let mut ft = 0u64;
        let leap = SystemTime {
            year: 2024,
            month: 2,
            day: 29,
            hour: 23,
            minute: 59,
            second: 59,
            milliseconds: 999,
            day_of_week: 0,
        };
        assert_eq!(SystemTimeToFileTime(&leap, &mut ft), 1);
        assert_eq!(FileTimeToSystemTime(&ft, &mut st), 1);
        assert_eq!(
            SystemTime {
                day_of_week: 0,
                ..st
            },
            leap
        );
        assert_eq!(st.day_of_week, 4);
        let bad = SystemTime {
            year: 2023,
            month: 2,
            day: 29,
            ..Default::default()
        };
        assert_eq!(SystemTimeToFileTime(&bad, &mut ft), 0);
        assert_eq!(le(), err::INVALID_PARAMETER);
        assert_eq!(FileTimeToSystemTime(&u64::MAX, &mut st), 0);

        let mut local = 0u64;
        let mut back = 0u64;
        assert_eq!(FileTimeToLocalFileTime(&y2k, &mut local), 1);
        assert_eq!(LocalFileTimeToFileTime(&local, &mut back), 1);
        assert_eq!(back, y2k);

        let mut now = 0u64;
        GetSystemTimePreciseAsFileTime(&mut now);
        assert!(now > 133_000_000_000_000_000);
    }
    assert_eq!(unix_to_filetime(0, 0), 116_444_736_000_000_000);
    assert_eq!(filetime_to_unix(116_444_736_000_000_123), (0, 12_300));
}

#[test]
fn file_error_mapping() {
    assert_eq!(errno_to_win32(libc::ENOENT), err::FILE_NOT_FOUND);
    assert_eq!(errno_to_win32(libc::ENOSPC), err::DISK_FULL);
    assert_eq!(errno_to_win32(libc::EACCES), err::ACCESS_DENIED);
    assert_eq!(errno_to_win32(libc::EEXIST), err::FILE_EXISTS);
    for e in [
        err::HANDLE_EOF,
        err::ACCESS_DENIED,
        err::DISK_FULL,
        err::NOT_SUPPORTED,
        err::SHARING_VIOLATION,
    ] {
        assert_eq!(nt_to_win32(win32_to_nt(e)), e);
    }
}

#[test]
fn std_handles_and_file_types() {
    setup();
    unsafe {
        let (i, o, e) = (
            GetStdHandle(-10i32 as u32),
            GetStdHandle(-11i32 as u32),
            GetStdHandle(-12i32 as u32),
        );
        assert!(
            i != INVALID_HANDLE_VALUE && o != INVALID_HANDLE_VALUE && e != INVALID_HANDLE_VALUE
        );
        assert!(i != o && o != e);
        assert_eq!(GetStdHandle(-11i32 as u32), o, "stable");
        assert_eq!(GetFileType(i), 2);
        assert_eq!(GetFileType(o), 2);
        assert_eq!(GetStdHandle(5), INVALID_HANDLE_VALUE);
        assert_eq!(le(), err::INVALID_HANDLE);
        // SetStdHandle: stored as given, per id; bad ids fail.
        let f = open(
            "T:\\std_redirect.tmp",
            RW,
            CREATE_ALWAYS,
            FILE_FLAG_DELETE_ON_CLOSE,
        );
        assert_ne!(f, INVALID_HANDLE_VALUE);
        assert_eq!(GetFileType(f), 1);
        assert_eq!(SetStdHandle(-12i32 as u32, f), 1);
        assert_eq!(GetStdHandle(-12i32 as u32), f);
        assert_eq!(GetStdHandle(-11i32 as u32), o);
        assert_eq!(SetStdHandle(-12i32 as u32, e), 1);
        assert_eq!(GetStdHandle(-12i32 as u32), e);
        assert_eq!(SetStdHandle(7, f), 0);
        assert_eq!(le(), err::INVALID_HANDLE);
        // Directories are DISK too; NUL is CHAR; others are UNKNOWN / ERROR_INVALID_HANDLE.
        let d = open(
            "T:\\",
            GENERIC_READ,
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS,
        );
        assert_eq!(GetFileType(d), 1);
        let n = open("NUL", RW, OPEN_EXISTING, 0);
        assert_eq!(GetFileType(n), 2);
        for h in [d, n, f] {
            CloseHandle(h);
        }
        assert_eq!(GetFileType(f), 0);
        assert_eq!(le(), err::INVALID_HANDLE);
        assert_eq!(GetFileType(INVALID_HANDLE_VALUE), 0);
        assert_eq!(le(), err::INVALID_HANDLE);
    }
}
