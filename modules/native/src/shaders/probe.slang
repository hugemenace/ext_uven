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


import shared.gpu;


// Each index's result is `index * PROBE_MULTIPLIER + salt`, which `gpu/vulkan/mod.rs` checks.
static const uint PROBE_MULTIPLIER = 3;

// The device self-test. If a bake produced nothing, the first question is whether the device can run anything
// at all, and a test that needs no geometry and no acceleration structure tells a faulty card apart from a
// faulty bake. The pattern below is computed and not a constant, so a descriptor bound to the wrong slot or a
// dispatch of the wrong size gives a wrong result, and not the zeros that an unwritten buffer already holds.


struct Probe {
    uint count;
    // The caller's own number, returned in the low lane. A push
    // constant that never changes cannot show that it arrived.
    uint salt;
};

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> answers;
[[vk::push_constant]] ConstantBuffer<Probe> probe;


[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void main(uint3 id: SV_DispatchThreadID) {
    if (id.x >= probe.count) {
        return;
    }

    answers[id.x] = id.x * PROBE_MULTIPLIER + probe.salt;
}
