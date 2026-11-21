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

use std::cell::Cell;
use std::ffi::{CStr, CString, c_void};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::thread::JoinHandle;

use ash::vk;
use gpu_allocator::vulkan::{Allocator, AllocatorCreateDesc};

use crate::gpu::backend::{Capabilities, Vendor};

// Set this variable to any value to turn on validation. It is off by default, because
// the layer inspects every command, so no timing measured under it is meaningful. It is
// worth keeping: each mistake that took a debugger to find was a named message in it.
const VALIDATION: &str = "UVEN_VULKAN_VALIDATION";
const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";

// The ray tracing tier, which the baker needs. Every extension is KHR or EXT. No `VK_NV_*`
// or `VK_AMD_*` extension appears anywhere in the engine, because a fast path for one vendor
// is a second code path that is never tested on the other vendor. The packer needs none of
// these, so a card that supports the compute tier below and not this one can still pack.
const REQUIRED_RAY_TRACING: [&CStr; 5] = [
    ash::khr::acceleration_structure::NAME,
    ash::khr::deferred_host_operations::NAME,
    ash::khr::ray_query::NAME,
    ash::khr::ray_tracing_pipeline::NAME,
    ash::ext::conservative_rasterization::NAME,
];

// Each one is detected, and has a working fallback. Shader execution reordering is not
// among them and cannot be: `ash` 0.38 is generated from Vulkan headers older than the
// EXT promotion, which only have the vendor form, and vendor extensions are not used.
const OPTIONAL: [&CStr; 1] = [ash::ext::memory_budget::NAME];

// RADV's ray tracing is only usable from this Mesa version. Before it, the extensions exist but
// the performance does not, which is worse than refusing, because it looks as if the bake is slow.
const RADV_MESA_MINIMUM: (u32, u32) = (26, 0);

// Both tiers' results, decided once. `poll` runs on every UI redraw, so creating an instance and enumerating the
// physical devices happens only once: a few milliseconds once is nothing, and the same few milliseconds at redraw
// rate would not be. The device is still created lazily, and this only checks that there is a device to create.
struct Survey {
    // `Err` means the compute tier is not supported, so the whole GPU is refused.
    capabilities: Result<Capabilities, String>,
    // `Some(reason)` means the compute tier is supported and the
    // ray tracing tier is not: the card can pack and cannot bake.
    ray_tracing: Option<String>,
}

// `libvulkan`, loaded once and never released. `ash::Entry` owns the library handle, so dropping one calls `dlclose`
// on it, and every function pointer loaded through it, including the driver's, is invalidated. A background Blender
// holds nothing else open, so the library would really be unloaded, and the next unrelated call into the driver
// would abort far from the line that caused it. Everything else takes a clone, which shares the same handle.
fn loader() -> Result<&'static ash::Entry, String> {
    static LOADER: OnceLock<Result<ash::Entry, String>> = OnceLock::new();

    LOADER
        .get_or_init(|| {
            // SAFETY: the entry is initialised once and kept for the life of the
            // process, which is the lifetime every handle loaded through it needs.
            unsafe { ash::Entry::load() }
                .map_err(|_| "No Vulkan runtime was found. Install or update your graphics driver".to_string())
        })
        .as_ref()
        .map_err(Clone::clone)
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

    SURVEY.get_or_init(inspect)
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

fn inspect() -> Survey {
    let refused = |reason: String| Survey {
        capabilities: Err(reason),
        ray_tracing: None,
    };

    // SAFETY: the instance is created and destroyed inside this call, and the loader behind
    // it lives as long as the process, so nothing it returned is invalidated on the way out.
    unsafe {
        let entry = match loader() {
            Ok(entry) => entry,
            Err(problem) => return refused(problem),
        };

        let instance = match create_instance(entry, false) {
            Ok(instance) => instance,
            Err(problem) => return refused(problem),
        };

        let found = choose(&instance);
        let described = found.map(|physical| describe(&instance, physical));

        instance.destroy_instance(None);

        match described {
            Some(capabilities) => Survey {
                ray_tracing: ray_tracing_refusal(&capabilities),
                capabilities: Ok(capabilities),
            },
            None => refused("No graphics card supports Vulkan 1.3. Update your graphics driver".to_string()),
        }
    }
}

// Why the chosen card cannot bake, in its own terms. The driver minimum is checked here and not
// in `describe`, because an out-of-date Mesa only stops baking: packing on that machine works.
fn ray_tracing_refusal(capabilities: &Capabilities) -> Option<String> {
    if !capabilities.ray_tracing {
        return Some(format!(
            "{} does not support hardware ray tracing, which baking requires",
            capabilities.device_name
        ));
    }

    check_driver(capabilities.vendor, &capabilities.driver).err()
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

// A live device. The session's device stays in `SESSION` until the process ends, and a static is never
// dropped, so `Drop` only runs for a device that a test opens itself. Python never unloads a native
// library, so if the extension is disabled and enabled again, it uses the same device. The field order
// is the drop order, and it matters in two ways: `ash::Entry` owns `libvulkan`, so dropping it first
// would unload the library under every function pointer loaded through it. And `Allocator` must return
// its memory before `destroy_device`, so it is an `Option` that this type's `Drop` can take.
pub struct Device {
    pub allocator: Option<Allocator>,
    pub device: ash::Device,
    pub acceleration: ash::khr::acceleration_structure::Device,
    pub queue: vk::Queue,
    pub pool: vk::CommandPool,
    // The alignment a build's scratch address must have, which is not the alignment the allocator
    // returns. Over-allocating by it and rounding up is what the specification's own sample does.
    pub scratch_alignment: u64,
    // If `VK_EXT_memory_budget` is not enabled, reading the budget is
    // invalid, and a driver that allows it anyway reports every heap as full.
    has_memory_budget: bool,
    // Whether an allocation or a submit failed for want of video memory since this was last taken. Every
    // failure reaches the bake as a message, so this is how it tells a full card from any other failure.
    out_of_memory: Cell<bool>,
    physical: vk::PhysicalDevice,
    messenger: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    instance: ash::Instance,
    _loader: ash::Entry,
}

impl Device {
    pub fn open() -> Result<Device, String> {
        // The device is refused on the survey's own result, and not on a second, differently
        // worded one, because a machine that failed `gpu_problem()` and then failed device
        // creation for another reason would give two bug reports about one card.
        survey().as_ref().map_err(Clone::clone)?;

        // SAFETY: every handle below is held by `opening` from when it is created, which destroys
        // it on any early return, until the returned `Device` takes it and destroys it instead.
        unsafe {
            // A clone of the loader that lives as long as the process. It shares the same library handle,
            // so the `Entry` this device keeps can be dropped with it without unloading anything.
            let entry = loader()?.clone();
            let validating = validation_requested(&entry);
            let mut opening = Opening::new(create_instance(&entry, validating)?);
            let instance = opening.instance.clone();

            if validating {
                opening.messenger = Some(attach_messenger(&entry, &instance)?);
            }

            let Some(physical) = choose(&instance) else {
                return Err("No graphics card supports Vulkan 1.3. Update your graphics driver".to_string());
            };

            let capabilities = describe(&instance, physical);

            // Which tier this card supports decides what is requested below. Enabling a
            // feature the device does not have makes `create_device` fail, so a compute-only
            // card would be refused at the last step by a chain written for the baker.
            let tracing = capabilities.ray_tracing;
            let queue_family = queue_family(&instance, physical);
            let priorities = [1.0f32];
            let queue_infos = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family)
                .queue_priorities(&priorities)];

            let supported = extensions(&instance, physical);
            let is_supported = |name: &CStr| supported.iter().any(|held| held.as_c_str() == name);
            let mut names: Vec<*const i8> = Vec::new();

            if tracing {
                names.extend(REQUIRED_RAY_TRACING.iter().map(|name| name.as_ptr()));
            }

            for name in OPTIONAL {
                if is_supported(name) {
                    names.push(name.as_ptr());
                }
            }

            // The compute tier, which is all the packer needs from the card: buffer device address, because
            // the allocator is configured for it, scalar block layout, because it keeps a host struct and its
            // Slang declaration the same bytes, and 1.3's own two features, which every 1.3 device must offer.
            let mut vulkan12 = vk::PhysicalDeviceVulkan12Features::default()
                .buffer_device_address(true)
                .scalar_block_layout(true);
            let mut vulkan13 = vk::PhysicalDeviceVulkan13Features::default()
                .synchronization2(true)
                .dynamic_rendering(true);

            // Everything below this is for the baker, and is only requested on a card that supports the ray tracing
            // tier. Descriptor indexing is what the shading attribute lookup needs, and the rest are for the raster.
            // A fragment shader with no colour attachment needs `fragmentStoresAndAtomics` to reach a storage buffer
            // at all, the 64-bit atomic decides which triangle takes a subtexel, and dynamic rendering lets the pass
            // run without a render pass object and a framebuffer for attachments it does not have.
            //
            // `shaderInt64` and `shaderDrawParameters` are separate requests from the two above them. A 64-bit atomic
            // is enabled by `shaderBufferInt64Atomics`, but declaring the SPIR-V `Int64` capability at all needs
            // `shaderInt64`, and the module that does the atomic declares both. `SV_VertexID` is similar: Slang gives
            // it D3D's zero-based meaning by subtracting the base vertex, which needs the `DrawParameters`
            // capability. The driver ran the raster correctly either way, so only a validation layer reports this.
            let mut core = vk::PhysicalDeviceFeatures::default();
            let mut vulkan11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut structures =
                vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default().acceleration_structure(true);
            let mut ray_query = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
            let mut pipeline = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default().ray_tracing_pipeline(true);

            if tracing {
                core = core.fragment_stores_and_atomics(true).shader_int64(true);
                vulkan11 = vulkan11.shader_draw_parameters(true);
                vulkan12 = vulkan12
                    .descriptor_indexing(true)
                    .runtime_descriptor_array(true)
                    .shader_storage_buffer_array_non_uniform_indexing(true)
                    .timeline_semaphore(true)
                    .shader_buffer_int64_atomics(true);
            }

            let mut info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queue_infos)
                .enabled_extension_names(&names)
                .enabled_features(&core)
                .push_next(&mut vulkan11)
                .push_next(&mut vulkan12)
                .push_next(&mut vulkan13);

            if tracing {
                info = info
                    .push_next(&mut structures)
                    .push_next(&mut ray_query)
                    .push_next(&mut pipeline);
            }

            let device = instance
                .create_device(physical, &info, None)
                .map_err(|error| format!("Could not open the graphics card: {error}"))?;

            opening.device = Some(device.clone());

            let acceleration = ash::khr::acceleration_structure::Device::new(&instance, &device);
            let queue = device.get_device_queue(queue_family, 0);

            let pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(queue_family),
                    None,
                )
                .map_err(|error| format!("the command pool could not be created: {error}"))?;

            opening.pool = Some(pool);

            let allocator = Allocator::new(&AllocatorCreateDesc {
                instance: instance.clone(),
                device: device.clone(),
                physical_device: physical,
                debug_settings: Default::default(),
                buffer_device_address: true,
                allocation_sizes: Default::default(),
            })
            .map_err(|error| format!("the memory allocator could not be created: {error}"))?;

            let mut structure_properties = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
            let mut all = vk::PhysicalDeviceProperties2::default().push_next(&mut structure_properties);

            instance.get_physical_device_properties2(physical, &mut all);

            let messenger = opening.finish();

            Ok(Device {
                allocator: Some(allocator),
                device,
                acceleration,
                queue,
                pool,
                scratch_alignment: u64::from(structure_properties.min_acceleration_structure_scratch_offset_alignment),
                has_memory_budget: is_supported(ash::ext::memory_budget::NAME),
                out_of_memory: Cell::new(false),
                physical,
                messenger,
                instance,
                _loader: entry,
            })
        }
    }

    // Live memory, read again each time and not cached: Blender shares the card, and what was free when the
    // device opened says nothing about what is free for the next tile. `None` if `VK_EXT_memory_budget` is
    // not available, and then the engine allocates and handles any failure, without refusing.
    pub fn available_bytes(&self) -> Option<u64> {
        if !self.has_memory_budget {
            return None;
        }

        // SAFETY: `physical` and `instance` are this device's own and outlive the call, and the extension is enabled.
        unsafe { memory_budget(&self.instance, self.physical) }
    }

    // Notes `error` if it is the card running out of memory, and returns it unchanged.
    pub fn noted(&self, error: vk::Result) -> vk::Result {
        if error == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY {
            self.note_out_of_memory();
        }

        error
    }

    pub fn note_out_of_memory(&self) {
        self.out_of_memory.set(true);
    }

    pub fn take_out_of_memory(&self) -> bool {
        self.out_of_memory.replace(false)
    }

    // One command buffer, recorded, submitted and waited on. Every submit in the engine is a barrier between two phases
    // that must be ordered anyway, such as an upload before a build, so a fence is all the synchronisation it needs.
    pub fn submit<F: FnOnce(&ash::Device, vk::CommandBuffer)>(&self, record: F) -> Result<(), String> {
        // SAFETY: the command buffer is allocated and freed here. `run` returns only once
        // the queue has completed it, or once recording, the submit or the wait has failed.
        unsafe {
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);

            let command = self
                .device
                .allocate_command_buffers(&info)
                .map_err(|error| format!("command buffer: {error}"))?[0];
            let ran = self.run(command, record);

            self.device.free_command_buffers(self.pool, &[command]);

            ran
        }
    }

    // SAFETY: `command` must be a primary command buffer from `self.pool` that is not in use.
    unsafe fn run<F: FnOnce(&ash::Device, vk::CommandBuffer)>(
        &self,
        command: vk::CommandBuffer,
        record: F,
    ) -> Result<(), String> {
        // SAFETY: the fence is created, used and destroyed here, after the wait on it.
        unsafe {
            let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);

            self.device
                .begin_command_buffer(command, &begin)
                .map_err(|error| format!("begin: {error}"))?;

            record(&self.device, command);

            self.device
                .end_command_buffer(command)
                .map_err(|error| format!("end: {error}"))?;

            let fence = self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|error| format!("fence: {error}"))?;
            let commands = [command];
            let submit = vk::SubmitInfo::default().command_buffers(&commands);

            let waited = self
                .device
                .queue_submit(self.queue, &[submit], fence)
                .and_then(|()| self.device.wait_for_fences(&[fence], true, u64::MAX));

            self.device.destroy_fence(fence, None);

            waited.map_err(|error| format!("submit: {}", self.noted(error)))
        }
    }
}

// The handles `Device::open` has created so far. If `open` returns early, dropping this destroys them in
// the reverse order of their creation. `finish` empties it once the `Device` that destroys them is built.
struct Opening {
    instance: ash::Instance,
    messenger: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    device: Option<ash::Device>,
    pool: Option<vk::CommandPool>,
    finished: bool,
}

impl Opening {
    fn new(instance: ash::Instance) -> Opening {
        Opening {
            instance,
            messenger: None,
            device: None,
            pool: None,
            finished: false,
        }
    }

    // Returns the messenger, the one handle that moves into the `Device` and is not a clone.
    fn finish(&mut self) -> Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)> {
        self.finished = true;

        self.messenger.take()
    }
}

impl Drop for Opening {
    fn drop(&mut self) {
        if self.finished {
            return;
        }

        // SAFETY: nothing has been submitted to the device yet, and every handle here was created by `open`.
        unsafe {
            if let Some(device) = &self.device {
                if let Some(pool) = self.pool {
                    device.destroy_command_pool(pool, None);
                }

                device.destroy_device(None);
            }

            if let Some((utils, messenger)) = self.messenger.take() {
                utils.destroy_debug_utils_messenger(messenger, None);
            }

            self.instance.destroy_instance(None);
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: the wait makes the rest safe, since every handle
        // destroyed below might otherwise still be used by work in flight.
        unsafe {
            let _ = self.device.device_wait_idle();

            // Before `destroy_device` and before the messenger, because the allocator's own `Drop`
            // frees device memory, and it warns about anything still held without crashing.
            drop(self.allocator.take());

            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);

            if let Some((utils, messenger)) = self.messenger.take() {
                utils.destroy_debug_utils_messenger(messenger, None);
            }

            self.instance.destroy_instance(None);
        }
    }
}

// SAFETY: the caller owns `entry` for the duration and destroys the returned instance.
unsafe fn create_instance(entry: &ash::Entry, validating: bool) -> Result<ash::Instance, String> {
    unsafe {
        // 1.3 is the minimum: synchronization2 is in core, and so are the 1.2 features the rest of the
        // engine assumes. A loader that cannot offer it is reported here, and not at the first missing call.
        let offered = entry
            .try_enumerate_instance_version()
            .ok()
            .flatten()
            .unwrap_or(vk::API_VERSION_1_0);

        if offered < vk::API_VERSION_1_3 {
            return Err(format!(
                "UVen requires Vulkan 1.3, but this machine has {}.{}. Update your graphics driver",
                vk::api_version_major(offered),
                vk::api_version_minor(offered),
            ));
        }

        let application = vk::ApplicationInfo::default()
            .application_name(c"UVen")
            .api_version(vk::API_VERSION_1_3);

        let layers = [VALIDATION_LAYER.as_ptr()];
        let debug = [ash::ext::debug_utils::NAME.as_ptr()];
        let mut create = vk::InstanceCreateInfo::default().application_info(&application);

        if validating {
            create = create.enabled_layer_names(&layers).enabled_extension_names(&debug);
        }

        entry
            .create_instance(&create, None)
            .map_err(|error| format!("Could not start Vulkan: {error}"))
    }
}

// Whether validation is requested and the layer is installed. A layer that is requested but
// not installed would otherwise fail instance creation with an error that names neither.
fn validation_requested(entry: &ash::Entry) -> bool {
    if std::env::var_os(VALIDATION).is_none() {
        return false;
    }

    // SAFETY: `entry` is loaded and outlives the call.
    let layers = unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
    let installed = layers
        .iter()
        .any(|layer| layer.layer_name_as_c_str().is_ok_and(|name| name == VALIDATION_LAYER));

    if !installed {
        eprintln!("uven: {VALIDATION} is set but VK_LAYER_KHRONOS_validation is not installed");
    }

    installed
}

// The driver calls this, so it must not panic or unwind: an `extern "system"` function that unwinds
// aborts the process, and a validation message is something to read, not a reason to abort.
unsafe extern "system" fn report(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _kinds: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    // SAFETY: the driver guarantees `data` and its message pointer for the duration of the call.
    let message = unsafe { CStr::from_ptr((*data).p_message) };

    eprintln!("uven: vulkan {severity:?} {}", message.to_string_lossy());

    vk::FALSE
}

// SAFETY: the caller owns both handles and destroys the returned messenger before the instance.
unsafe fn attach_messenger(
    entry: &ash::Entry,
    instance: &ash::Instance,
) -> Result<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT), String> {
    unsafe {
        let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::WARNING | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(report));

        let utils = ash::ext::debug_utils::Instance::new(entry, instance);
        let messenger = utils
            .create_debug_utils_messenger(&info, None)
            .map_err(|error| format!("the validation messenger could not be created: {error}"))?;

        eprintln!("uven: {VALIDATION_LAYER:?} is on, so nothing this session reports is a timing");

        Ok((utils, messenger))
    }
}

// A card that can bake is chosen first, then a discrete card, then the card with the most device-local memory,
// because VRAM is the main limit, and a laptop's integrated card would otherwise be chosen for being listed
// first. Ray tracing ranks above being discrete: a compute-only card can be chosen, so on a machine with both,
// the card that cannot bake could otherwise be picked, and baking would be unavailable for the session.
//
// A software implementation is never chosen. Mesa's lavapipe has every extension the
// baker needs and is installed by default on most distributions, so on a machine whose
// card cannot trace, it would win the ranking and run the bake slowly on the CPU.
//
// SAFETY: the caller owns `instance` for the duration.
unsafe fn choose(instance: &ash::Instance) -> Option<vk::PhysicalDevice> {
    unsafe {
        let mut best: Option<(vk::PhysicalDevice, bool, bool, u64)> = None;

        for physical in instance.enumerate_physical_devices().ok()? {
            let properties = instance.get_physical_device_properties(physical);

            if properties.device_type == vk::PhysicalDeviceType::CPU || !computes(instance, physical) {
                continue;
            }

            let tracing = traces(instance, physical);
            let discrete = properties.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
            let memory = device_local_bytes(instance, physical);

            if best.is_none_or(|(_, held_tracing, held_discrete, held_memory)| {
                (tracing, discrete, memory) > (held_tracing, held_discrete, held_memory)
            }) {
                best = Some((physical, tracing, discrete, memory));
            }
        }

        best.map(|(physical, _, _, _)| physical)
    }
}

// The compute tier: Vulkan 1.3 and the two 1.2 features everything here is built on. No extension
// is needed, because a packer only uses storage buffers, push constants and workgroup memory.
//
// SAFETY: the caller owns both handles for the duration.
unsafe fn computes(instance: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    unsafe {
        let properties = instance.get_physical_device_properties(physical);

        if properties.api_version < vk::API_VERSION_1_3 {
            return false;
        }

        let mut vulkan12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut vulkan13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut vulkan12)
            .push_next(&mut vulkan13);

        instance.get_physical_device_features2(physical, &mut features);

        vulkan12.buffer_device_address == vk::TRUE
            && vulkan12.scalar_block_layout == vk::TRUE
            && vulkan13.synchronization2 == vk::TRUE
            && vulkan13.dynamic_rendering == vk::TRUE
    }
}

// The ray-tracing tier, on top of the compute one. SAFETY: the caller owns both handles.
unsafe fn traces(instance: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    unsafe {
        let held = extensions(instance, physical);

        if !REQUIRED_RAY_TRACING
            .iter()
            .all(|name| held.iter().any(|found| found.as_c_str() == *name))
        {
            return false;
        }

        let mut ray_query = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
        let mut structures = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
        let mut pipeline = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default();
        let mut vulkan11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut vulkan12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut ray_query)
            .push_next(&mut structures)
            .push_next(&mut pipeline)
            .push_next(&mut vulkan11)
            .push_next(&mut vulkan12);

        instance.get_physical_device_features2(physical, &mut features);

        // Read from the chain before the links are, or `features`
        // would still borrow every struct that the checks below read.
        let fragment_stores = features.features.fragment_stores_and_atomics;
        let int64 = features.features.shader_int64;

        ray_query.ray_query == vk::TRUE
            && structures.acceleration_structure == vk::TRUE
            && pipeline.ray_tracing_pipeline == vk::TRUE
            && vulkan12.timeline_semaphore == vk::TRUE
            && vulkan12.shader_buffer_int64_atomics == vk::TRUE
            && vulkan11.shader_draw_parameters == vk::TRUE
            && fragment_stores == vk::TRUE
            && int64 == vk::TRUE
    }
}

// SAFETY: the caller owns both handles for the duration.
unsafe fn extensions(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Vec<CString> {
    unsafe {
        instance
            .enumerate_device_extension_properties(physical)
            .unwrap_or_default()
            .iter()
            .map(|extension| extension.extension_name_as_c_str().unwrap_or(c"").to_owned())
            .collect()
    }
}

// The family that every pass and readback is submitted to.
//
// SAFETY: the caller owns both handles for the duration.
unsafe fn queue_family(instance: &ash::Instance, physical: vk::PhysicalDevice) -> u32 {
    unsafe {
        instance
            .get_physical_device_queue_family_properties(physical)
            .iter()
            .position(|family| {
                family
                    .queue_flags
                    .contains(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS)
            })
            .unwrap_or(0) as u32
    }
}

// SAFETY: the caller owns both handles for the duration.
unsafe fn describe(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Capabilities {
    unsafe {
        let mut driver_properties = vk::PhysicalDeviceDriverProperties::default();
        let mut all = vk::PhysicalDeviceProperties2::default().push_next(&mut driver_properties);

        instance.get_physical_device_properties2(physical, &mut all);

        let properties = all.properties;
        let name = properties
            .device_name_as_c_str()
            .unwrap_or(c"unnamed")
            .to_string_lossy()
            .into_owned();
        let driver_name = driver_properties
            .driver_name_as_c_str()
            .unwrap_or(c"")
            .to_string_lossy()
            .into_owned();
        let driver_info = driver_properties
            .driver_info_as_c_str()
            .unwrap_or(c"")
            .to_string_lossy()
            .into_owned();
        let vendor = vendor_of(driver_properties.driver_id);

        Capabilities {
            device_name: name,
            driver: format!("{driver_name} {driver_info}").trim().to_string(),
            vendor,
            ray_tracing: traces(instance, physical),
        }
    }
}

fn vendor_of(driver: vk::DriverId) -> Vendor {
    match driver {
        vk::DriverId::NVIDIA_PROPRIETARY => Vendor::Nvidia,
        vk::DriverId::MESA_RADV => Vendor::Radv,
        vk::DriverId::AMD_PROPRIETARY | vk::DriverId::AMD_OPEN_SOURCE => Vendor::AmdProprietary,
        vk::DriverId::INTEL_OPEN_SOURCE_MESA | vk::DriverId::INTEL_PROPRIETARY_WINDOWS => Vendor::Intel,
        _ => Vendor::Other,
    }
}

// Only RADV has a minimum version, so an out-of-date Mesa gets a message that says what to update, and not
// a crash or a wrong bake. NVIDIA's minimum is enforced by the extension list, and the other two drivers
// are untested and not blocked, so neither is refused on a version number that nobody has measured.
fn check_driver(vendor: Vendor, info: &str) -> Result<(), String> {
    if vendor != Vendor::Radv {
        return Ok(());
    }

    let (major, minor) = RADV_MESA_MINIMUM;

    match mesa_version(info) {
        Some(found) if found >= RADV_MESA_MINIMUM => Ok(()),
        Some((found_major, found_minor)) => Err(format!(
            "Hardware ray tracing requires Mesa {major}.{minor} or newer, but this is \
             {found_major}.{found_minor}. Update Mesa"
        )),
        // A driver string that is not recognised. Refusing it could block a machine that works.
        None => Ok(()),
    }
}

// "Mesa 26.0.0" or "Mesa 26.0.0 (LLVM 19.1.0)", which is what RADV puts in `driverInfo`.
fn mesa_version(info: &str) -> Option<(u32, u32)> {
    let numbers = info
        .split_whitespace()
        .find(|word| word.starts_with(|first: char| first.is_ascii_digit()))?;
    let mut parts = numbers.split('.');

    let major = parts.next()?.parse().ok()?;
    let minor = parts.next().unwrap_or("0").parse().unwrap_or(0);

    Some((major, minor))
}

// SAFETY: the caller owns both handles for the duration.
unsafe fn device_local_bytes(instance: &ash::Instance, physical: vk::PhysicalDevice) -> u64 {
    unsafe {
        let memory = instance.get_physical_device_memory_properties(physical);

        memory.memory_heaps[..memory.memory_heap_count as usize]
            .iter()
            .filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|heap| heap.size)
            .max()
            .unwrap_or(0)
    }
}

// The free space in the largest device-local heap: its budget minus what this process
// already uses from it. Blender's own usage is included in the budget the driver
// reports, which is why the extension is worth using: other programs also use the card.
//
// SAFETY: the caller owns both handles for the duration, and the caller checks for the extension.
unsafe fn memory_budget(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Option<u64> {
    unsafe {
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut properties = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);

        instance.get_physical_device_memory_properties2(physical, &mut properties);

        let memory = properties.memory_properties;

        (0..memory.memory_heap_count as usize)
            .filter(|heap| {
                memory.memory_heaps[*heap]
                    .flags
                    .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            })
            .map(|heap| budget.heap_budget[heap].saturating_sub(budget.heap_usage[heap]))
            .max()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mesa_driver_string_parses_to_its_version() {
        assert_eq!(mesa_version("Mesa 26.0.0"), Some((26, 0)));
        assert_eq!(mesa_version("Mesa 25.3.1 (LLVM 19.1.0)"), Some((25, 3)));
        assert_eq!(mesa_version("Mesa 26"), Some((26, 0)));
        assert_eq!(mesa_version("NVIDIA"), None);
        assert_eq!(mesa_version(""), None);
    }

    #[test]
    fn radv_below_the_mesa_floor_is_refused_and_nothing_else_is() {
        assert!(check_driver(Vendor::Radv, "Mesa 26.0.0").is_ok());
        assert!(check_driver(Vendor::Radv, "Mesa 25.3.1").is_err());

        // A string that cannot be parsed is not refused, because
        // blocking a machine that works would be worse than the risk.
        assert!(check_driver(Vendor::Radv, "something else entirely").is_ok());

        // No other driver has a minimum version.
        assert!(check_driver(Vendor::Nvidia, "").is_ok());
        assert!(check_driver(Vendor::AmdProprietary, "Mesa 1.0").is_ok());
        assert!(check_driver(Vendor::Intel, "Mesa 1.0").is_ok());
    }
}
