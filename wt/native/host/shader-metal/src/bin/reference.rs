//! `xsm-ref <container> <case dir> [--out <dir>]`: the container's compute program run by
//! the CPU reference executor (`xenora_shader_metal::reference`) on a test case in the format
//! of the hand-written kernels' contract (`r<i>.bin` per entry of the program's `used` list,
//! `case.txt`). Every resource after the run is written as `<out or case dir/ref>/r<i>.bin`
//! (a heap view as `heap<slot>.bin`), and the run's report is printed.
//!
//! `xsm-ref --census <container>...`: per container, the mnemonics of its compute program
//! the executor does not implement (nothing: the whole program can run). Nothing is run.

use std::path::PathBuf;

use xenora_shader_metal::reference::{self, Case};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--census") && args.len() > 1 {
        let mut clean = 0;
        for path in &args[1..] {
            let found = std::fs::read(path)
                .map_err(|e| e.to_string())
                .and_then(|c| reference::census(&c));
            match found {
                Ok(list) if list.is_empty() => clean += 1,
                Ok(list) => {
                    let text: Vec<String> = list
                        .iter()
                        .map(|(name, count, offset)| {
                            format!("{name} x{count} (first at {offset:#x})")
                        })
                        .collect();
                    println!("{path}: not implemented: {}", text.join(", "));
                }
                Err(e) => println!("{path}: {e}"),
            }
        }
        println!(
            "{clean} of {} containers: every instruction implemented",
            args.len() - 1
        );
        return;
    }
    let mut out = None;
    let mut plain = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--out" => out = Some(PathBuf::from(it.next().expect("--out takes a directory"))),
            other if other.starts_with("--") => panic!("unknown option {other}"),
            _ => plain.push(PathBuf::from(a)),
        }
    }
    let [container, dir] = &plain[..] else {
        eprintln!(
            "usage: xsm-ref <container> <case dir> [--out <dir>]\n       xsm-ref --census <container>..."
        );
        std::process::exit(2);
    };
    let fail = |e: String| -> ! {
        eprintln!("xsm-ref: {e}");
        std::process::exit(1);
    };
    let bytes =
        std::fs::read(container).unwrap_or_else(|e| fail(format!("{}: {e}", container.display())));
    let program = reference::program(&bytes).unwrap_or_else(|e| fail(e));
    let mut case = Case::read(dir, program.used.len()).unwrap_or_else(|e| fail(e));
    let report = reference::run(&bytes, &mut case).unwrap_or_else(|e| fail(e));
    let out = out.unwrap_or_else(|| dir.join("ref"));
    std::fs::create_dir_all(&out).unwrap_or_else(|e| fail(format!("{}: {e}", out.display())));
    let write = |name: String, bytes: &[u8]| {
        let path = out.join(name);
        std::fs::write(&path, bytes).unwrap_or_else(|e| fail(format!("{}: {e}", path.display())));
    };
    for (i, bytes) in case.resources.iter().enumerate() {
        write(format!("r{i}.bin"), bytes);
    }
    for (slot, bytes, _) in &case.heap {
        write(format!("heap{slot}.bin"), bytes);
    }
    print!("{report}");
    println!("resources after the run: {}", out.display());
}
