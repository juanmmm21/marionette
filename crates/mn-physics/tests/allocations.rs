//! Dar un paso no reserva memoria. Va solo en su fichero porque cuenta lo que reserva todo el programa.
#![allow(clippy::unwrap_used)]

mod common;

use common::{HINGE, SLIDER, body, chain};
use mn_math::Vec3;
use mn_model::Base;
use mn_physics::{Loads, Settings, Simulation};

#[global_allocator]
static ALLOCATOR: dhat::Alloc = dhat::Alloc;

#[test]
fn a_step_reserves_no_memory() {
    let link = body(1.0, Vec3::X * 0.1, 0.1);
    let model = chain(
        Base::Floating,
        link,
        &[
            ("arm", HINGE, Vec3::X, link),
            ("hand", SLIDER, Vec3::X, link),
        ],
    );
    let loads = Loads::new(&model, Vec3::Z * -9.81);
    let mut simulation = Simulation::new(model, Settings::new(1e-3)).unwrap();

    let _profiler = dhat::Profiler::builder().testing().build();
    let before = dhat::HeapStats::get().total_blocks;
    for _ in 0..100 {
        simulation.step(&loads, &[0.1, 0.2]).unwrap();
    }
    assert_eq!(dhat::HeapStats::get().total_blocks, before);
    // Que el contador cuenta de verdad.
    drop(std::hint::black_box(vec![0u8; 16]));
    assert_eq!(dhat::HeapStats::get().total_blocks, before + 1);
}
