//! Census of heap picks: for every shader container given (files or
//! folders), how its picks from the resource heap get their index.
//!   cargo run --release -p victory-shader --example picks -- <dir|file>... [--show <hash>]
use victory_shader::resource::{PickIndex, heap_picks_of_container};

fn main() {
    let mut files = Vec::new();
    let mut show = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--show" {
            show = args.next();
            continue;
        }
        if a == "--why" {
            victory_shader::resource::PICK_WHY.store(true, std::sync::atomic::Ordering::Relaxed);
            continue;
        }
        let p = std::path::PathBuf::from(a);
        if p.is_dir() {
            files.extend(
                std::fs::read_dir(&p)
                    .into_iter()
                    .flatten()
                    .flatten()
                    .map(|e| e.path()),
            );
        } else {
            files.push(p);
        }
    }
    files.sort();
    // per stage: programs, with picks, all known, some known, none known; picks by kind
    let mut by_stage: std::collections::BTreeMap<String, [u64; 10]> = Default::default();
    for f in &files {
        let name = f
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        if let Some(h) = &show
            && !name.starts_with(h.as_str())
        {
            continue;
        }
        let stage = name.split('.').nth(1).unwrap_or("?").to_owned();
        let Ok(bytes) = std::fs::read(f) else {
            continue;
        };
        let row = by_stage.entry(stage).or_default();
        row[0] += 1;
        let Some(picks) = std::panic::catch_unwind(|| heap_picks_of_container(&bytes))
            .ok()
            .flatten()
        else {
            row[9] += 1;
            continue;
        };
        if show.is_some() {
            for p in &picks {
                println!(
                    "{name}: offset {:#x} shift {} dwords {} {:?}",
                    p.offset, p.shift, p.dwords, p.index
                );
            }
        }
        if picks.is_empty() {
            continue;
        }
        row[1] += 1;
        let gpu = picks.iter().filter(|p| p.index == PickIndex::Gpu).count();
        row[if gpu == 0 {
            2
        } else if gpu < picks.len() {
            3
        } else {
            4
        }] += 1;
        for p in &picks {
            row[match p.index {
                PickIndex::Fixed
                | PickIndex::RootConstant { .. }
                | PickIndex::TableConstantBuffer { .. } => 5,
                PickIndex::Computed(_) => 6,
                PickIndex::Gpu => 7,
            }] += 1;
        }
    }
    println!(
        "stage programs with_picks all_known some_known none_known | picks: direct computed gpu | not_analysed"
    );
    for (stage, r) in by_stage {
        println!(
            "{stage} {} {} {} {} {} | {} {} {} | {}",
            r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[9]
        );
    }
}
