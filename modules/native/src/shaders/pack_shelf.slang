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
// UVen: Ray-traced map and texture baker with fast GPU UV packing
// Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
// ~~~


import shared.gpu;
import shared.pack;


// How many box heights a batch may have, which is the stride of `offsets`.
static const uint MAX_HEIGHTS = 32;

// Each candidate's intervals are followed by this many slots of its own, as `shelf.rs` allows for.
static const uint SLOTS_PAST_INTERVALS = 3;

// A placement is its x and y.
static const uint PLACEMENT_WORDS = 2;

static const uint MODE_COUNT = 0;
static const uint MODE_FIRST = 1;
static const uint MODE_WRITE = 2;
static const uint MODE_CAPACITY = 3;
static const uint MODE_PLACE = 4;
static const uint MODE_ROOM = 5;
static const uint MODE_COMMIT = 6;

struct Interval {
    uint start;
    uint length;
    uint y;
    uint room;
};

struct ShelfSettings {
    uint mode;
    uint candidate_first;
    uint candidate_end;
    uint width;
    uint height;
    uint words_per_row;
    uint low_x;
    uint low_y;
    uint high_x;
    uint high_y;
    uint box_width;
    uint box_height;
    uint count;
    uint item_base;
    uint items;
    uint radius;
    uint gap;
    uint bucket;
    uint max_intervals;
    // The height's narrowest box: an interval shorter than this takes nothing at this height.
    uint narrowest;
};

// Each candidate's band phase for each height.
[[vk::binding(0, 0)]] StructuredBuffer<uint> offsets;
[[vk::binding(1, 0)]] StructuredBuffer<uint> kernel;
// The scan's fine row bits (`pack_scan.slang`), so the shelves continue from the map that
// the searched and shaped islands left. The scan's other maps are out of date by then.
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> bits;
[[vk::binding(3, 0)]] RWStructuredBuffer<Interval> intervals;
// Per candidate, per band: how many intervals the band has, and after the first pass,
// where the band's intervals start. The last entry of a candidate is its interval count.
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> bands;
// Per candidate, per interval: how many boxes of the current size the intervals before it hold, from the first
// live interval up to the one that takes the last box. The entry after that is the total. Each interval takes
// as many boxes as it holds, in order, so every box's place follows from this running total, which makes the
// pass first-fit-decreasing and data-parallel at once. After every interval come where the size's intervals
// end, and the first live interval: the intervals before it are too full for any box left at this height.
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> totals;
// Per candidate, per box: x and y, or `NONE` for a box that found no room.
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> placements;
[[vk::push_constant]] ConstantBuffer<ShelfSettings> settings;


uint row_base(uint candidate, uint y) {
    return (candidate * settings.height + y) * settings.words_per_row;
}


uint pitch() {
    return settings.box_height + settings.radius;
}


uint phase(uint candidate) {
    return offsets[candidate * MAX_HEIGHTS + settings.bucket] % pitch();
}


uint band_count(uint candidate) {
    uint first = settings.low_y + phase(candidate);

    if (first + settings.box_height > settings.high_y) {
        return 0;
    }

    return (settings.high_y - settings.box_height - first) / pitch() + 1;
}


uint band_slot(uint candidate, uint band) {
    return candidate * (settings.height + 1) + band;
}


uint interval_slot(uint candidate, uint index) {
    return candidate * (settings.max_intervals + SLOTS_PAST_INTERVALS) + index;
}


// The free columns of a band's word: clear where any of its rows is blocked, and outside the region.
uint band_word(uint candidate, uint y, uint word) {
    uint blocked = 0;

    for (uint row = 0; row < settings.box_height; ++row) {
        blocked |= bits[row_base(candidate, y + row) + word];
    }

    uint free_bits = ~blocked;
    uint base_bit = word * WORD_BITS;

    if (base_bit < settings.low_x) {
        free_bits &= settings.low_x - base_bit >= WORD_BITS ? 0 : ~((1u << (settings.low_x - base_bit)) - 1);
    }

    if (base_bit + WORD_BITS > settings.high_x) {
        free_bits &= settings.high_x <= base_bit ? 0 : (1u << (settings.high_x - base_bit)) - 1;
    }

    return free_bits;
}


// Reads a band's free intervals, and counts them, or writes them from `write_at`.
uint walk_band(uint candidate, uint band, bool write, uint write_at, uint write_end) {
    uint y = settings.low_y + phase(candidate) + band * pitch();
    uint found = 0;
    uint run_start = NONE;
    uint words = settings.words_per_row;

    for (uint word = 0; word < words; ++word) {
        uint free_bits = band_word(candidate, y, word);
        uint base_bit = word * WORD_BITS;
        uint consumed = 0;

        while (consumed < WORD_BITS) {
            uint remaining = free_bits >> consumed;

            if (run_start == NONE) {
                if (remaining == 0) {
                    break;
                }

                consumed += firstbitlow(remaining);
                run_start = base_bit + consumed;
            }

            uint inverted = ~(free_bits >> consumed);
            uint ones = inverted == 0 ? WORD_BITS - consumed : min(firstbitlow(inverted), WORD_BITS - consumed);

            consumed += ones;

            if (consumed < WORD_BITS) {
                uint end = base_bit + consumed;

                if (end - run_start >= settings.narrowest) {
                    if (write && write_at + found < write_end) {
                        Interval interval;
                        interval.start = run_start;
                        interval.length = end - run_start;
                        interval.y = y;
                        interval.room = interval.length + settings.gap;
                        intervals[interval_slot(candidate, write_at + found)] = interval;
                    }

                    found += 1;
                }

                run_start = NONE;
            }
        }
    }

    if (run_start != NONE && words * WORD_BITS - run_start >= settings.narrowest) {
        uint end = words * WORD_BITS;

        if (write && write_at + found < write_end) {
            Interval interval;
            interval.start = run_start;
            interval.length = end - run_start;
            interval.y = y;
            interval.room = interval.length + settings.gap;
            intervals[interval_slot(candidate, write_at + found)] = interval;
        }

        found += 1;
    }

    return found;
}


void count_band(uint index) {
    uint per_candidate = settings.height;
    uint candidate = settings.candidate_first + index / per_candidate;
    uint band = index % per_candidate;

    if (candidate >= settings.candidate_end || band >= band_count(candidate)) {
        return;
    }

    bands[band_slot(candidate, band)] = walk_band(candidate, band, false, 0, 0);
}


// Turns each band's count into where its intervals start, capped at the buffer's size.
void first_intervals(uint candidate) {
    if (candidate >= settings.candidate_end) {
        return;
    }

    uint count = band_count(candidate);
    uint running = 0;

    for (uint band = 0; band < count; ++band) {
        uint slot = band_slot(candidate, band);
        uint here = bands[slot];

        bands[slot] = running;
        running = min(running + here, settings.max_intervals);
    }

    bands[band_slot(candidate, count)] = running;
    totals[live_slot(candidate)] = 0;
}


void write_band(uint index) {
    uint per_candidate = settings.height;
    uint candidate = settings.candidate_first + index / per_candidate;
    uint band = index % per_candidate;

    if (candidate >= settings.candidate_end || band >= band_count(candidate)) {
        return;
    }

    uint start = bands[band_slot(candidate, band)];
    uint end = bands[band_slot(candidate, band + 1)];

    walk_band(candidate, band, true, start, end);
}


uint interval_count(uint candidate) {
    return bands[band_slot(candidate, band_count(candidate))];
}


uint used_slot(uint candidate) {
    return interval_slot(candidate, settings.max_intervals + 1);
}


uint live_slot(uint candidate) {
    return interval_slot(candidate, settings.max_intervals + 2);
}


void capacity(uint candidate) {
    if (candidate >= settings.candidate_end) {
        return;
    }

    uint count = interval_count(candidate);
    uint step = settings.box_width + settings.gap;
    uint running = 0;
    uint used = totals[live_slot(candidate)];

    while (used < count && running < settings.count) {
        uint slot = interval_slot(candidate, used);

        totals[slot] = running;
        running += intervals[slot].room / step;
        used += 1;
    }

    totals[interval_slot(candidate, used)] = running;
    totals[used_slot(candidate)] = used;
}


void place(uint index) {
    uint candidate = settings.candidate_first + index / settings.count;
    uint item = index % settings.count;

    if (candidate >= settings.candidate_end) {
        return;
    }

    uint out = (candidate * settings.items + settings.item_base + item) * PLACEMENT_WORDS;
    uint count = totals[used_slot(candidate)];

    placements[out] = NONE;
    placements[out + 1] = NONE;

    if (item >= totals[interval_slot(candidate, count)]) {
        return;
    }

    // The last interval whose running total is at most `item`. The interval after it holds more.
    uint low = totals[live_slot(candidate)];
    uint high = count;

    while (high - low > 1) {
        uint middle = (low + high) / 2;

        if (totals[interval_slot(candidate, middle)] <= item) {
            low = middle;
        } else {
            high = middle;
        }
    }

    Interval interval = intervals[interval_slot(candidate, low)];
    uint used = interval.length + settings.gap - interval.room;
    uint step = settings.box_width + settings.gap;

    placements[out] = interval.start + used + (item - totals[interval_slot(candidate, low)]) * step;
    placements[out + 1] = interval.y;
}


// Removes the current size's boxes from each interval's room, once they are placed.
void room(uint candidate) {
    if (candidate >= settings.candidate_end) {
        return;
    }

    uint used = totals[used_slot(candidate)];
    uint live = totals[live_slot(candidate)];
    uint step = settings.box_width + settings.gap;

    for (uint index = live; index < used; ++index) {
        uint slot = interval_slot(candidate, index);
        uint before = totals[slot];
        uint holds = intervals[slot].room / step;

        intervals[slot].room -= min(holds, settings.count - before) * step;
    }

    uint count = interval_count(candidate);
    uint least = settings.narrowest + settings.gap;

    while (live < count && intervals[interval_slot(candidate, live)].room < least) {
        live += 1;
    }

    totals[live_slot(candidate)] = live;
}


void fill_bits(uint base_index, uint start, uint end) {
    uint x = start;

    while (x < end) {
        uint bit = x % WORD_BITS;
        uint count = min(WORD_BITS - bit, end - x);
        uint mask = count == WORD_BITS ? NONE : (((1u << count) - 1) << bit);

        bits[base_index + x / WORD_BITS] |= mask;
        x += count;
    }
}


// One row: every band whose dilated rows reach it marks its intervals' used spans. The boxes in an
// interval are exactly `gap` apart, so a band's dilation is one span per interval. Beyond the rows where
// the kernel is as wide as `gap`, that blocks a little more than the boxes need, which is always safe.
void commit(uint index) {
    uint candidate = settings.candidate_first + index / settings.height;
    uint row = index % settings.height;

    if (candidate >= settings.candidate_end) {
        return;
    }

    uint count = band_count(candidate);
    int first_y = int(settings.low_y + phase(candidate));
    int radius = int(settings.radius);
    int lowest = (int(row) - radius - int(settings.box_height) - first_y) / int(pitch()) - 1;
    int highest = (int(row) + radius - first_y) / int(pitch()) + 1;

    for (int band = max(lowest, 0); band <= min(highest, int(count) - 1); ++band) {
        int y = first_y + band * int(pitch());
        int top = y + int(settings.box_height);

        if (int(row) < y - radius || int(row) >= top + radius) {
            continue;
        }

        uint distance = int(row) < y ? uint(y - int(row)) : (int(row) >= top ? uint(int(row) - top + 1) : 0);
        int half_width = int(kernel[distance]);
        uint first = bands[band_slot(candidate, uint(band))];
        uint end = bands[band_slot(candidate, uint(band) + 1)];

        for (uint slot_index = first; slot_index < end; ++slot_index) {
            Interval interval = intervals[interval_slot(candidate, slot_index)];
            uint used = interval.length + settings.gap - interval.room;

            if (used == 0) {
                continue;
            }

            int start = max(int(interval.start) - half_width, 0);
            int stop = min(int(interval.start + used - settings.gap) + half_width, int(settings.width));

            if (start < stop) {
                fill_bits(row_base(candidate, row), uint(start), uint(stop));
            }
        }
    }
}


[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void main(uint3 id: SV_DispatchThreadID) {
    uint index = id.x;

    switch (settings.mode) {
    case MODE_COUNT:
        count_band(index);
        break;
    case MODE_FIRST:
        first_intervals(settings.candidate_first + index);
        break;
    case MODE_WRITE:
        write_band(index);
        break;
    case MODE_CAPACITY:
        capacity(settings.candidate_first + index);
        break;
    case MODE_PLACE:
        place(index);
        break;
    case MODE_ROOM:
        room(settings.candidate_first + index);
        break;
    default:
        commit(index);
        break;
    }
}
