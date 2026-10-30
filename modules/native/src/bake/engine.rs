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

use std::sync::{Mutex, MutexGuard, TryLockError};

use crate::bake::scene::Residency;
use crate::gpu::device::{self, Device};

static RESIDENCY: Mutex<Option<Residency>> = Mutex::new(None);

// A borrowed view of the device and of the acceleration structures on it, which are under
// separate locks. The packer shares the device. The structures belong to the baker alone, and
// take seconds and gigabytes to rebuild, so they are kept between two bakes of one scene.
//
// The device lock is always taken first and the residency lock second, to avoid a deadlock.
pub struct Engine<'a> {
    pub device: &'a mut Device,
    pub residency: &'a mut Residency,
}

// Runs `work` with the session's engine, and opens the device if nothing has opened it yet.
pub fn with_engine<T>(work: impl FnOnce(&mut Engine<'_>) -> Result<T, String>) -> Result<T, String> {
    device::with_device(|device| {
        let mut held = lock()?;
        let residency = held.get_or_insert_with(Residency::default);

        work(&mut Engine { device, residency })
    })
}

// Frees every structure the session holds, and returns how many it freed. The structures are keyed
// by mesh contents, so a changed mesh never reuses an old structure, and clearing only frees memory.
pub fn clear() -> usize {
    // A session that has never baked has no residency and no device. Opening a
    // device to free nothing would make clearing the cache create the device.
    if lock().is_ok_and(|held| held.as_ref().is_none_or(|residency| residency.is_empty())) {
        return 0;
    }

    with_engine(|engine| Ok(engine.residency.clear(engine.device))).unwrap_or(0)
}

pub fn resident() -> usize {
    let Ok(held) = lock() else {
        return 0;
    };

    held.as_ref().map_or(0, Residency::len)
}

// The structures held and their compacted bytes, without waiting: a bake holds the lock until it ends, and the
// panels that show this redraw while it runs. `None` while a bake holds it, or if an earlier failure left it.
pub fn usage() -> Option<(usize, u64)> {
    match RESIDENCY.try_lock() {
        Ok(held) => Some(
            held.as_ref()
                .map_or((0, 0), |residency| (residency.len(), residency.bytes())),
        ),
        Err(TryLockError::WouldBlock | TryLockError::Poisoned(_)) => None,
    }
}

fn lock() -> Result<MutexGuard<'static, Option<Residency>>, String> {
    RESIDENCY
        .lock()
        .map_err(|_| "the GPU engine was left locked by an earlier failure — restart Blender".to_string())
}
