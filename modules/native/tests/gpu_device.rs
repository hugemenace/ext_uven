//
//     ▗ ▐▖  ▂▏  ▃▅ ▄▇▛▀▔
//    ▕█▁█▏▟▘▓▌▗▓▀▁ █▙▅▏
//    ▟█▜▓▕█▕█▘▓▘▝▒▏█▒▃▄▖ ▂           ▁  ▂▂▃▅▆▇▛
//    ▟▌▟▌▕█▓▀ ▜▅▆▛ ▀▀▔▔ ▟▓▏  ▅▅   ▄▇█▓▀▐██▛▀▀▔
//    ▔▏▓▘▕▃   ▁▂▂▄▄ ▃  ▗█▛  ▟█▓ ▕██▀▔  ▓█▂▃▖
//   ▗▆▖  ▓█▏▗▇█▒▛▀▔▐█▙ ▟▓▏ ▟█▜█▂▟█▏    ██▀▀▔
//   ███▏▟██▏▟█▒▂▂  ▓██▌█▛▗▆███▒▛▜█▄▂▂▃▃█▙▄▄▄▄▏
//  ▗██▒▓███▏██▓▛▘ ▕█████▌▐█▀▔▐█▙ ▀▜▓▛▀▔▀▀▀▀▔▔
//  ▟█▘██▛▓█▏█▙▂▂▃▃▕██░██▏▝▘  ▕██
//  █▌ ▝▘ ██▏▜▛▛▀▀▔ ▔▔ ▐█▏
//  ▝▏    ▜█▖
//        ▝█▏
//
// UVen: GPU UV packing and hardware ray-traced texture baking
// Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
// ~~~

// The device starts, reports what it is, runs a shader committed as SPIR-V, and is destroyed without leaking.
//
// A machine with no capable card skips these tests and prints why, and does not fail.
// CI has no GPU and cannot run them, and a skip that says there is no device is a
// different report from a test that passed. Run with `--nocapture` to read either.

use _native::gpu::device::{self, Device};
use _native::gpu::vulkan;

// `None` if there is a card to test, and `Some(reason)` if the whole file should be skipped.
fn unavailable() -> Option<&'static str> {
    device::problem()
}

#[test]
fn the_survey_answers_without_creating_a_device() {
    // The survey is what `gpu_problem()` reads at UI redraw rate, so it matters as much that the call
    // is cheap and repeatable as what it returns. A second call must not enumerate the devices again.
    let first = device::survey();
    let second = device::survey();

    assert!(
        std::ptr::eq(first, second),
        "the survey is cached, so both calls are the same answer"
    );

    match first {
        Ok(capabilities) => {
            println!("{}, {}", capabilities.device_name, capabilities.driver);

            assert!(!capabilities.device_name.is_empty());
        }
        Err(problem) => {
            println!("no capable device: {problem}");

            assert!(
                !problem.is_empty(),
                "a refusal has to say why, or `poll_gpu` has nothing to report"
            );
        }
    }
}

#[test]
fn a_device_opens_and_runs_a_committed_shader() {
    if let Some(problem) = unavailable() {
        println!("skipped — {problem}");

        return;
    }

    let mut device = Device::open().expect("the survey said this card is capable");

    // The whole chain end to end: the committed `.spv` embedded with `include_bytes!`,
    // a module, a pipeline, a descriptor, a push constant, a dispatch and a readback.
    // The salt shows that the push constant arrived, so that is not assumed.
    vulkan::probe(&mut device, 7).expect("the device self-test");
    vulkan::probe(&mut device, 1_000_003).expect("the device self-test, on a different salt");
}

#[test]
fn a_device_can_be_opened_and_torn_down_repeatedly() {
    if let Some(problem) = unavailable() {
        println!("skipped — {problem}");

        return;
    }

    for pass in 0..3 {
        let mut device = Device::open().expect("the survey said this card is capable");

        vulkan::probe(&mut device, pass).expect("the device self-test");

        drop(device);
    }
}

// What tells the bake that the card is full and not broken in some other way. A buffer far larger than any
// card's memory must fail, be noted as the card running out, and leave no note behind once the note is taken.
#[test]
fn an_allocation_larger_than_the_card_is_noted_as_running_out_of_memory() {
    if let Some(problem) = unavailable() {
        println!("skipped — {problem}");

        return;
    }

    let mut device = Device::open().expect("the survey said this card is capable");
    let terabyte = 1u64 << 40;
    let made = device.buffer(
        "too-large",
        terabyte,
        ash::vk::BufferUsageFlags::STORAGE_BUFFER,
        gpu_allocator::MemoryLocation::GpuOnly,
    );

    assert!(made.is_err(), "a terabyte buffer was allocated");
    assert!(
        device.take_out_of_memory(),
        "the failure was not noted: {:?}",
        made.err()
    );
    assert!(!device.take_out_of_memory(), "taking the note leaves none");
}
