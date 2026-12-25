//! `lab-collect`: Mac Inkling pull-queue collector and local sandboxed Inkling turn CLI.

mod collector;

use lab_primitives::{io_error, MAX_TURN_REQUEST_BYTES};
use std::{
    env,
    io::{self, Read, Write},
};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match &words[..] {
        ["collect", config] => collector::run_collector_loop(config, false),
        ["collect", "--once", config] => collector::run_collector_loop(config, true),
        ["inkling-turn", config, checkpoint] => {
            let mut req = Vec::new();
            io::stdin()
                .take(MAX_TURN_REQUEST_BYTES.saturating_add(1))
                .read_to_end(&mut req)
                .and_then(|_| collector::run_inkling_turn(config, checkpoint, &req))
                .and_then(|resp| io::stdout().write_all(&resp))
        }
        ["warm-metal-cache", config] => collector::warm_metal_cache(config, "post"),
        ["warm-metal-cache", config, checkpoint] => {
            collector::warm_metal_cache(config, checkpoint)
        }
        _ => Err(io_error(
            "usage: lab-collect collect [--once] CONFIG | inkling-turn CONFIG CHECKPOINT | warm-metal-cache CONFIG [CHECKPOINT]",
        )),
    };
    if let Err(e) = result {
        eprintln!("lab-collect: {e}");
        std::process::exit(1);
    }
}
