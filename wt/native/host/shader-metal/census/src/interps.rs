//! `xsm-interps <capture dir>`: how every captured pixel program reads its
//! attributes, from victory-shader's I/O raising (`io::raise`).
//!
//! GFX10 pixel code interpolates for itself: `v_interp_p1`/`p2` weigh an
//! attribute's P0, P1 - P0 and P2 - P0 with i and j, `v_interp_mov` reads
//! one of the three. Loaded i and j and P0 alone are ordinary host inputs
//! (interpolated, flat). Everything else needs the three vertices' values in
//! the pixel stage: that is what this tool lists, one row per pixel program
//! with such a read, with the weights' expressions so the forms can be
//! counted.
//!
//! Output (stdout): `hash  class  rows  detail`; classes: `weights` (a
//! half with a computed weight, or a first half read as data), `diff` (P10
//! or P20 of an interpolated attribute), or both. The forms of the weights
//! are counted on stderr. `--plain` raises the wave's values
//! (`io::raise`) instead of each lane's (`io::raise_lanes`, what
//! `emit::translate` uses); `--dump` prints the code with each
//! interpolation's reading; `--only <hash prefix>`, `--depth <n>`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::io::{self, Input, Interp};
use victory_shader::ir::{Program, Reg, Value};
use victory_shader::native::StageIo;
use victory_shader::{Container, FourCC, HwStage, spill};

struct Defs<'a> {
    p: &'a Program,
    io: &'a io::Io,
    defs: HashMap<Value, (usize, usize)>,
    phis: HashMap<Value, (usize, usize)>,
}

impl Defs<'_> {
    /// `v` as an expression of the program's inputs, `depth` instructions deep.
    fn expr(&self, v: Value, depth: u32) -> String {
        if let Some((_, input)) = self.io.inputs.iter().find(|i| i.0 == v) {
            return match input {
                Input::Barycentric { kind, index } => {
                    format!("{}{kind:?}", ["i", "j", "w"][usize::from(*index)])
                }
                other => format!("{other:?}"),
            };
        }
        if let Some((reg, _)) = self.p.inputs.iter().find(|i| i.1 == v) {
            return format!("in:{reg:?}");
        }
        if depth == 0 {
            return "..".into();
        }
        if let Some(&(b, i)) = self.phis.get(&v) {
            let args: BTreeSet<String> = self.p.blocks[b].phis[i]
                .args
                .iter()
                .filter(|a| **a != v)
                .map(|a| self.expr(*a, depth - 1))
                .collect();
            return format!("phi({})", args.into_iter().collect::<Vec<_>>().join("|"));
        }
        let Some(&(b, i)) = self.defs.get(&v) else {
            return "?".into();
        };
        let inst = &self.p.blocks[b].insts[i];
        let name = inst.name();
        let operands: Vec<Operand> = match &inst.fields {
            Fields::Valu(x) => x.src.clone(),
            Fields::Vintrp { src, attr, .. } => vec![*attr, *src],
            _ => return name.into(),
        };
        let mut parts = Vec::new();
        for o in operands {
            parts.push(match o {
                Operand::Vector { reg, .. } => match inst.read(Reg::V(reg)) {
                    Some(r) => self.expr(r, depth - 1),
                    None => "?".into(),
                },
                Operand::Scalar { code, .. } => format!("s{code}"),
                Operand::Const(c) => format!("#{c}"),
                Operand::Literal(l) => format!("{:?}", f32::from_bits(l)),
                Operand::Attr { index, chan, .. } => format!("a{index}.{chan}"),
            });
        }
        format!(
            "{}({})",
            name.trim_start_matches("v_").trim_end_matches("_f32"),
            parts.join(",")
        )
    }
}

fn main() {
    let mut it = std::env::args().skip(1);
    let capture = PathBuf::from(
        it.next()
            .expect("usage: xsm-interps <capture dir> [--depth n] [--only prefix]"),
    );
    let (mut depth, mut only, mut dump, mut plain) = (6u32, None, false, false);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--depth" => depth = it.next().and_then(|d| d.parse().ok()).expect("--depth n"),
            "--only" => only = it.next(),
            "--dump" => dump = true,
            "--plain" => plain = true,
            other => panic!("unknown option {other}"),
        }
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(capture.join("shaders"))
        .expect("the capture's shaders directory")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".pixel.dxbc"))
        })
        .collect();
    files.sort();
    let mut classes: BTreeMap<String, u32> = BTreeMap::new();
    let mut forms: BTreeMap<String, u32> = BTreeMap::new();
    for path in files {
        let hash = path.file_name().unwrap().to_str().unwrap()[..16].to_owned();
        if only.as_ref().is_some_and(|o| !hash.starts_with(o.as_str())) {
            continue;
        }
        let bytes = std::fs::read(&path).unwrap();
        let Ok(c) = Container::parse(&bytes) else {
            continue;
        };
        let Some(part) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else {
            continue;
        };
        let Ok(programs) = victory_shader::native_programs(part.data) else {
            continue;
        };
        let Some(native) = programs.into_iter().find(|p| p.stage == HwStage::Ps) else {
            continue;
        };
        let Ok(p) = spill::build(&native) else {
            continue;
        };
        // As `emit::translate` raises it: by lane where the program structures.
        let st = victory_shader::structure::structure(&p);
        let raised = if plain {
            io::raise(&p, &native)
        } else {
            io::raise_lanes(&p, &native, st.as_ref().ok())
        };
        let Ok(io) = raised else { continue };
        let StageIo::Ps { inputs, .. } = &native.io else {
            continue;
        };
        if dump {
            println!("{hash}: {inputs:?}");
            for (b, block) in p.blocks.iter().enumerate() {
                println!(
                    "block {b} (preds {:?}, exit {:?}), {} phis",
                    block.preds,
                    block.exit,
                    block.phis.len()
                );
                for (i, inst) in block.insts.iter().enumerate() {
                    let mark = io.interps.iter().find(|x| x.0 == (b, i)).map_or(
                        String::new(),
                        |x| match &x.1 {
                            Interp::Interpolated { barycentric, .. } => {
                                format!("   ; {barycentric:?}")
                            }
                            Interp::Vertex { vertex, .. } => format!("   ; vertex {vertex}"),
                            Interp::Weighted { .. } => "   ; WEIGHTED".into(),
                        },
                    );
                    println!(
                        "  {:#06x} {}{mark}",
                        inst.machine.offset,
                        inst.machine.text(native.wave64)
                    );
                }
            }
        }
        let d = Defs {
            p: &p,
            io: &io,
            defs: p
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(b, k)| {
                    k.insts
                        .iter()
                        .enumerate()
                        .flat_map(move |(i, inst)| inst.writes.iter().map(move |w| (w.1, (b, i))))
                })
                .collect(),
            phis: p
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(b, k)| {
                    k.phis
                        .iter()
                        .enumerate()
                        .map(move |(i, f)| (f.value, (b, i)))
                })
                .collect(),
        };
        let interpolated = |row: u8| {
            io.interps.iter().any(|(_, i)| match i {
                Interp::Interpolated { attribute, .. } | Interp::Weighted { attribute } => {
                    attribute.row == row
                }
                Interp::Vertex { .. } => false,
            })
        };
        // Rows read per vertex, as `Lower::per_vertex` decides.
        let mut rows: BTreeMap<u8, Vec<String>> = BTreeMap::new();
        let (mut weighted, mut diffs) = (false, false);
        for (site, interp) in &io.interps {
            let inst = &p.blocks[site.0].insts[site.1];
            match interp {
                Interp::Weighted { attribute } => {
                    weighted = true;
                    let src = match &inst.fields {
                        Fields::Vintrp { src, .. } => Some(*src),
                        Fields::Valu(v) => v.src.get(1).copied(),
                        _ => None,
                    };
                    let w = match src {
                        Some(Operand::Vector { reg, .. }) => {
                            inst.read(Reg::V(reg)).map(|v| d.expr(v, depth))
                        }
                        other => Some(format!("{other:?}")),
                    };
                    let half = if inst.name().starts_with("v_interp_p1") {
                        "p1"
                    } else {
                        "p2"
                    };
                    let form = format!("{half}[{}]", w.unwrap_or_default());
                    *forms.entry(form.clone()).or_default() += 1;
                    rows.entry(attribute.row)
                        .or_default()
                        .push(format!("c{}:{form}", attribute.channel));
                }
                Interp::Vertex { attribute, vertex }
                    if *vertex != 2 && interpolated(attribute.row) =>
                {
                    diffs = true;
                    rows.entry(attribute.row).or_default().push(format!(
                        "c{}:{}",
                        attribute.channel,
                        ["p10", "p20"][usize::from(*vertex)]
                    ));
                }
                _ => {}
            }
        }
        if rows.is_empty() {
            continue;
        }
        // What else reads those rows.
        for (_, interp) in &io.interps {
            match interp {
                Interp::Interpolated {
                    attribute,
                    barycentric,
                    ..
                } if rows.contains_key(&attribute.row) => {
                    rows.get_mut(&attribute.row)
                        .unwrap()
                        .push(format!("c{}:{barycentric:?}", attribute.channel));
                }
                Interp::Vertex {
                    attribute,
                    vertex: 2,
                } if rows.contains_key(&attribute.row) => {
                    rows.get_mut(&attribute.row)
                        .unwrap()
                        .push(format!("c{}:p0", attribute.channel));
                }
                _ => {}
            }
        }
        let class = match (weighted, diffs) {
            (true, true) => "weights+diff",
            (true, false) => "weights",
            (false, _) => "diff",
        };
        *classes.entry(class.into()).or_default() += 1;
        let detail: Vec<String> = rows
            .iter()
            .map(|(row, reads)| {
                let i = inputs.iter().find(|i| i.row == *row);
                let kind = i.map_or(String::new(), |i| {
                    format!(
                        "{:?}{}{}",
                        i.usage,
                        if i.flat { ",flat" } else { "" },
                        if i.fp16 { ",fp16" } else { "" }
                    )
                });
                let mut reads = reads.clone();
                reads.sort();
                reads.dedup();
                format!("row{row}({kind}){{{}}}", reads.join(" "))
            })
            .collect();
        println!("{hash}\t{class}\t{}\t{}", rows.len(), detail.join(" "));
    }
    eprintln!("classes: {classes:?}");
    let mut forms: Vec<_> = forms.into_iter().collect();
    forms.sort_by_key(|f| std::cmp::Reverse(f.1));
    for (form, n) in forms {
        eprintln!("{n:>6}  {form}");
    }
}
