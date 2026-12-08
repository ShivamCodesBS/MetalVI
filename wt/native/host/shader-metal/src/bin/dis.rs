//! `xsm-dis <container>`: the console program of a shader container as SP3 text, with the
//! facts of its record (wave size, user registers). A reading aid; nothing uses it.
use victory_shader::{Container, FourCC, gfx10, native_programs};

fn main() {
    let path = std::env::args().nth(1).expect("usage: xsm-dis <container>");
    let data = std::fs::read(&path).expect("read");
    let container = Container::parse(&data).expect("container");
    // (as `translate`: the program sits in the DXIL part, else in ACCC)
    let part = container
        .part(FourCC::DXIL)
        .or(container.part(FourCC::ACCC))
        .expect("no DXIL or ACCC part");
    for (n, program) in native_programs(part.data)
        .expect("native programs")
        .iter()
        .enumerate()
    {
        let code = program.patched_code();
        println!(
            "; program {n}: {:?} wave64={} code={} bytes vgprs={}",
            program.stage,
            program.wave64,
            code.len(),
            program.vgprs
        );
        println!(";   io {:?}", program.io);
        for p in &program.layout {
            println!(";   root {p:?}");
        }
        for u in &program.used {
            println!(";   used {u:?}");
        }
        match gfx10::decode(&code) {
            Ok(list) => {
                for i in &list {
                    println!("{:6x}: {}", i.offset, i.text(program.wave64));
                }
            }
            Err(e) => println!("; decode: {e}"),
        }
    }
}
