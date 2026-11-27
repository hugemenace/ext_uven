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

use std::sync::{Mutex, MutexGuard, OnceLock};
use std::thread::JoinHandle;

use crate::gpu::Device;
use crate::gpu::backend::Capabilities;
use crate::gpu::vulkan as backend;

// Both tiers' results, decided once. `poll` runs on every UI redraw, so creating an instance and enumerating the
// physical devices happens only once: a few milliseconds once is nothing, and the same few milliseconds at redraw
// rate would not be. The device is still created lazily, and this only checks that there is a device to create.
pub struct Survey {
    // `Err` means the compute tier is not supported, so the whole GPU is refused.
    pub capabilities: Result<Capabilities, String>,
    // `Some(reason)` means the compute tier is supported and the
    // ray tracing tier is not: the card can pack and cannot bake.
    pub ray_tracing: Option<String>,
}

// The survey started ahead of the first poll, until `finish_survey` waits for it.
static SURVEY_THREAD: Mutex<Option<JoinHandle<()>>> = Mutex::new(None);

// Starts the survey on a thread of its own, so the first panel to poll it finds the answer
// waiting, and not a Vulkan instance to create, which takes most of a second. A poll while it
// runs waits for it, holding the GIL, which the thread never takes, so the two cannot deadlock.
pub fn start_survey() {
    let handle = std::thread::spawn(|| {
        survey();
    });

    if let Ok(mut held) = SURVEY_THREAD.lock() {
        *held = Some(handle);
    }
}

// Waits for the survey `start_survey` started. Nothing may unload the Vulkan driver while the survey is inside it:
// the driver's teardown waits on a lock the survey holds, and the survey on state the teardown has removed. So this
// must run before the process exits, and it waits for the thread and not for its answer, which a test may replace.
pub fn finish_survey() {
    let handle = SURVEY_THREAD.lock().ok().and_then(|mut held| held.take());

    if let Some(handle) = handle {
        let _ = handle.join();
    }
}

fn surveyed() -> &'static Survey {
    static SURVEY: OnceLock<Survey> = OnceLock::new();

    SURVEY.get_or_init(backend::inspect)
}

pub fn survey() -> &'static Result<Capabilities, String> {
    &surveyed().capabilities
}

// Why this machine cannot use the GPU at all, or `None` if it can.
// `gpu_compute_problem()` reports this, and it is what the packer needs.
pub fn compute_problem() -> Option<&'static str> {
    survey().as_ref().err().map(String::as_str)
}

// Why this machine cannot bake, or `None` if it can. `gpu_problem()` reports this. A card that fails the
// compute tier also fails this one, with the same message, so one card gives one refusal and not two.
pub fn problem() -> Option<&'static str> {
    compute_problem().or_else(|| surveyed().ray_tracing.as_deref())
}

static SESSION: Mutex<Option<Device>> = Mutex::new(None);

// The session's device, opened by the first caller and kept until the process ends. The whole
// extension uses one device: the packer and the baker both need the card, and a second logical
// device would be a second allocator and a second command pool on the same hardware for no
// gain. The lock is held for a whole operation and not per call, because two jobs at once would
// compete for one card anyway, and otherwise two threads could each build the same thing.
pub fn with_device<T>(work: impl FnOnce(&mut Device) -> Result<T, String>) -> Result<T, String> {
    let mut held = hold()?;

    if held.is_none() {
        *held = Some(Device::open()?);
    }

    work(held.as_mut().expect("the device was opened above"))
}

fn hold() -> Result<MutexGuard<'static, Option<Device>>, String> {
    SESSION
        .lock()
        .map_err(|_| "The GPU was left locked by an earlier failure. Restart Blender".to_string())
}
