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


static const uint MODE_INIT = 0;
static const uint MODE_PRUNE = 1;
static const uint MODE_FLOOR = 2;
static const uint MODE_SEARCH = 3;
static const uint MODE_CHECK = 4;
static const uint MODE_PICK = 5;
static const uint MODE_COMMIT = 6;
static const uint MODE_ROWS = 7;
static const uint MODE_REDUCE = 8;
static const uint MODE_HANDOFF = 9;
static const uint MODE_COARSE_COMMIT = 10;
static const uint MODE_COARSE_ROWS = 11;

// The coarse map's cells are this many fine cells on a side. Each step searches the coarse map
// first, over every column and orientation. A coarse fit is a fine fit at the scaled position, so
// the fine search then only reads `span` columns around it, in that orientation and no higher. A
// candidate with no room on the coarse map searches the whole fine map in one window, which is
// rare. Both maps are in the same buffers, with the coarse map after every candidate's fine map.
static const uint COARSE = 4;

// A dispatch's route: `NONE` is the coarse map, `ROUTE_ANY` the fine map for every candidate,
// and the other two the fine map for the candidates the coarse search sent that way.
static const uint ROUTE_LOCAL = 0;
static const uint ROUTE_FALLBACK = 1;
static const uint ROUTE_ANY = 2;

static const uint PLACING_NONE = 0;
static const uint PLACING_TAKEN = 1;
static const uint PLACING_FOUND = 2;

static const uint STATUS_RUNNING = 0;
static const uint STATUS_FAILED = 1;

// A search thread reads this many columns, and a prune thread this many rows.
static const uint SEARCH_CHUNK = 16;
static const uint PRUNE_BLOCK = 32;

// The map holds vertical run lengths, one byte per cell: a free cell holds how many free cells continue
// upward from it, and a blocked cell holds `BLOCKED` plus how many blocked cells do, both capped at `CAPPED`,
// which means at least that many. A position fits if every column run of the island starts on a free cell
// with a run at least as long as itself, and a miss gives exactly how far up the next possible position is,
// so the search jumps and does not step. Concavities and holes are free runs, so islands can interlock.
static const uint BLOCKED = 0x80;
static const uint LENGTH = 0x7f;
static const uint CAPPED = 127;

// A cell is one byte, so a `uint` word holds four.
static const uint CELLS_PER_WORD = 4;
static const uint CELL_BITS = 8;
static const uint CELL_MASK = 0xff;

// In `shape_words`, a core run is its column, bottom and length, and
// a dilated run, along a column or a row, is its start and length.
static const uint CORE_RUN_WORDS = 3;
static const uint DILATED_RUN_WORDS = 2;

// A step's placement is its orientation, x and y, as `scan.rs`'s `Step` is.
static const uint STEP_WORDS = 3;

// One island at one orientation and one scale. `runs` is `run_count` (column, bottom, length) triples, longest
// first, which is the order a test tries them in. `dilated_columns` holds `dilated_width + 1` offsets, and column
// `k`'s dilated runs are the (bottom, length) pairs between two of them. `longest` is the longest horizontal run
// of each core row, and `rows` is the `row_count` rows that hold anything, longest first, which the row prune
// reads. `dilated_rows` is the dilated mask by rows, laid out like `dilated_columns`, for the row bitmap.
struct ShapeEntry {
    uint valid;
    uint core_width;
    uint core_height;
    uint radius;
    uint runs;
    uint run_count;
    uint dilated_columns;
    uint dilated_width;
    uint cells;
    uint rows;
    uint row_count;
    uint longest;
    uint dilated_rows;
    uint dilated_height;
    uint pad0;
    uint pad1;
};

struct CandidatePlan {
    uint order_offset;
    uint entry_base;
    uint low_x;
    uint low_y;
    uint high_x;
    uint high_y;
    uint pad0;
    uint pad1;
};

// `box_max` is exclusive, and `box_min > box_max` is an empty box. `placing` is `FOUND` once
// a window has a result, which stops the rest of the step's windows for this candidate, and
// `TAKEN` once the pick has recorded it, which the commits act on. `floor` is the lowest
// admissible row over the step's orientations, which the windows are measured from.
struct CandidateState {
    uint status;
    uint failed_step;
    uint placing;
    uint x;
    uint y;
    uint orientation;
    uint placed;
    uint floor;
    uint box_min_x;
    uint box_min_y;
    uint box_max_x;
    uint box_max_y;
    // Where the coarse search sent the fine search: near `center`, no higher than `cap`,
    // and only in orientation `only`, or, if the coarse map had no room, everywhere.
    uint route;
    uint cap;
    uint center;
    uint only;
};

struct ScanSettings {
    uint mode;
    uint candidate_first;
    uint candidate_end;
    uint orientations;
    uint step;
    uint step_count;
    uint width;
    uint height;
    // The column stride: `height` rounded up to whole words, so no word
    // holds two columns' cells, and two columns never write the same word.
    uint column_cells;
    uint dilated_width;
    uint dilated_height;
    uint words_per_row;
    // The current search window's height above the floor, and
    // the previous window's height, which is zero for the first.
    uint window;
    uint window_previous;
    // The arena's candidate capacity.
    uint capacity;
    // Above zero, the search reads this many columns around the candidate's centre and not all of them.
    uint span;
    uint route;
    // Where this dispatch's map starts in each buffer: zero for the fine
    // map, and after every candidate's fine map for the coarse one.
    uint cells_offset;
    uint rows_offset;
    uint bits_offset;
    uint lows_offset;
    uint results_offset;
    uint base_offset;
    uint entry_offset;
};

[[vk::binding(0, 0)]] StructuredBuffer<ShapeEntry> entries;
[[vk::binding(1, 0)]] StructuredBuffer<uint> shape_words;
[[vk::binding(2, 0)]] StructuredBuffer<uint> orders;
[[vk::binding(3, 0)]] StructuredBuffer<CandidatePlan> plans;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> cells;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> results;
[[vk::binding(6, 0)]] RWStructuredBuffer<CandidateState> states;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> placements;
// The pinned islands' map, one column stride per column, then its rows' longest
// free runs, then the same map as row bits. Every candidate starts from this.
[[vk::binding(8, 0)]] StructuredBuffer<uint> base;
// Each candidate's rows' longest free runs, and each candidate and
// orientation's lowest admissible row, followed by each prune block's.
[[vk::binding(9, 0)]] RWStructuredBuffer<uint> row_free;
[[vk::binding(10, 0)]] RWStructuredBuffer<uint> lows;
// Each candidate's map again as row bits, which makes finding a row's
// longest free run a few words' work, and not a whole row of cells.
[[vk::binding(11, 0)]] RWStructuredBuffer<uint> row_bits;
[[vk::push_constant]] ConstantBuffer<ScanSettings> settings;


uint search_chunks() {
    return (settings.width + SEARCH_CHUNK - 1) / SEARCH_CHUNK;
}


uint prune_blocks() {
    return (settings.height + PRUNE_BLOCK - 1) / PRUNE_BLOCK;
}


// Where the chunk minima start in `results`: after every candidate's column results.
uint minima_base() {
    return settings.results_offset + settings.capacity * settings.orientations * settings.width;
}


uint low_slot(uint candidate, uint orientation) {
    return settings.lows_offset + (candidate * settings.orientations + orientation) * (prune_blocks() + 1);
}


uint column_base(uint candidate, uint x) {
    return settings.cells_offset + (candidate * settings.width + x) * settings.column_cells;
}


uint read_cell(uint column, uint y) {
    uint index = column + y;

    return (cells[index / CELLS_PER_WORD] >> ((index % CELLS_PER_WORD) * CELL_BITS)) & CELL_MASK;
}


// The candidate's region on this dispatch's map. A coarse region
// only holds the coarse cells entirely inside the fine region.
CandidatePlan level_plan(uint candidate) {
    CandidatePlan plan = plans[candidate];

    if (settings.route == NONE) {
        plan.low_x = (plan.low_x + COARSE - 1) / COARSE;
        plan.low_y = (plan.low_y + COARSE - 1) / COARSE;
        plan.high_x = min(plan.high_x / COARSE, settings.width);
        plan.high_y = min(plan.high_y / COARSE, settings.height);
    }

    return plan;
}


// Whether a gated dispatch is for this candidate.
bool routed(CandidateState state) {
    return settings.route == NONE || settings.route == ROUTE_ANY || state.route == settings.route;
}


// How many orientations a windowed pass reads per candidate, and which orientation a walk index is.
uint walked_orientations() {
    return settings.route == ROUTE_LOCAL ? 1 : settings.orientations;
}


uint walked_orientation(CandidateState state, uint walk) {
    return settings.route == ROUTE_LOCAL ? state.only : walk;
}


uint searched_columns() {
    return settings.span == 0 ? settings.width : min(settings.span, settings.width);
}


ShapeEntry step_entry(uint candidate, uint orientation) {
    CandidatePlan plan = plans[candidate];
    uint island = orders[plan.order_offset + settings.step];

    return entries[settings.entry_offset + plan.entry_base + island * settings.orientations + orientation];
}


// How many free cells run upward from a free cell, reading past the cap only as far as `need`.
uint free_length(uint column, uint y, uint need) {
    uint value = read_cell(column, y);
    uint total = value;

    while (value == CAPPED && total < need && y + total < settings.height) {
        value = read_cell(column, y + total);

        if ((value & BLOCKED) != 0) {
            break;
        }

        total += value;
    }

    return total;
}


// The lowest `y` at which the shape fits with its core's first column at `x`, or `NONE`.
uint lowest(uint candidate, ShapeEntry entry, uint x, uint low_y, uint last_y) {
    uint y = low_y;
    uint hot = 0;

    while (y <= last_y) {
        bool moved = false;

        for (uint step = 0; step < entry.run_count && !moved; ++step) {
            uint index = step == 0 ? hot : (step <= hot ? step - 1 : step);
            uint run = entry.runs + index * CORE_RUN_WORDS;
            uint column = column_base(candidate, x + shape_words[run]);
            uint start = y + shape_words[run + 1];
            uint need = shape_words[run + 2];
            uint value = read_cell(column, start);

            if ((value & BLOCKED) != 0) {
                y += value & LENGTH;
                hot = index;
                moved = true;
            } else if (value < need) {
                uint length = value == CAPPED ? free_length(column, start, need) : value;

                if (length < need) {
                    y += length;
                    hot = index;
                    moved = true;
                }
            }
        }

        if (!moved) {
            return y;
        }
    }

    return NONE;
}


bool placeable(ShapeEntry entry, CandidatePlan plan) {
    return entry.valid != 0
        && plan.high_x >= plan.low_x + entry.core_width
        && plan.high_y >= plan.low_y + entry.core_height;
}


// `Atlas::row_admits`.
bool row_admits(uint candidate, ShapeEntry entry, uint y) {
    for (uint index = 0; index < entry.row_count; ++index) {
        uint row = shape_words[entry.rows + index];

        if (row_free[settings.rows_offset + candidate * settings.height + y + row] < shape_words[entry.longest + row]) {
            return false;
        }
    }

    return true;
}


// The lowest row of one block of rows that any position of this orientation could use. Everything below
// that row fails the row prune, which skips a packed map's dense bottom without reading a single column.
void prune(uint index) {
    uint blocks = prune_blocks();
    uint per_candidate = settings.orientations * blocks;
    uint candidate = settings.candidate_first + index / per_candidate;

    if (candidate >= settings.candidate_end) {
        return;
    }

    uint orientation = (index % per_candidate) / blocks;
    uint block = index % blocks;
    uint slot = low_slot(candidate, orientation) + 1 + block;

    lows[slot] = NONE;

    CandidateState state = states[candidate];

    if (state.status != STATUS_RUNNING) {
        return;
    }

    bool local = settings.route != NONE && state.route == ROUTE_LOCAL;

    if (local && orientation != state.only) {
        return;
    }

    ShapeEntry entry = step_entry(candidate, orientation);
    CandidatePlan plan = level_plan(candidate);

    if (!placeable(entry, plan)) {
        return;
    }

    uint first = max(plan.low_y, block * PRUNE_BLOCK);
    uint last = min(plan.high_y - entry.core_height, block * PRUNE_BLOCK + PRUNE_BLOCK - 1);

    if (local) {
        last = min(last, state.cap);
    }

    for (uint y = first; y <= last; ++y) {
        if (row_admits(candidate, entry, y)) {
            lows[slot] = y;

            return;
        }
    }
}


// The lowest admissible row over every orientation. The search windows are measured from it,
// so every orientation has searched every row up to a window's top before anything is taken.
void floor_of(uint candidate) {
    if (candidate >= settings.candidate_end) {
        return;
    }

    uint least = NONE;
    uint blocks = prune_blocks();

    for (uint orientation = 0; orientation < settings.orientations; ++orientation) {
        uint slot = low_slot(candidate, orientation);
        uint low = NONE;

        for (uint block = 0; block < blocks && low == NONE; ++block) {
            low = lows[slot + 1 + block];
        }

        lows[slot] = low;
        least = min(least, low);
    }

    states[candidate].floor = least;
    states[candidate].placing = PLACING_NONE;
}


// One column, over the rows the current window adds: from just above the last
// window's top, or from the orientation's own lowest admissible row for the first
// window. A result is stored as `y · width + x`, which orders results bottom-left.
uint search_column(uint candidate, CandidateState state, uint orientation, uint offset, uint columns) {
    uint low = lows[low_slot(candidate, orientation)];

    if (low == NONE) {
        return NONE;
    }

    uint half_span = settings.span / 2;
    uint left = min(state.center > half_span ? state.center - half_span : 0, settings.width - columns);
    uint x = settings.span == 0 ? offset : left + offset;
    ShapeEntry entry = step_entry(candidate, orientation);
    CandidatePlan plan = level_plan(candidate);

    if (x < plan.low_x || x > plan.high_x - entry.core_width) {
        return NONE;
    }

    uint start = settings.window_previous == 0 ? low : max(low, state.floor + settings.window_previous + 1);
    uint ceiling = min(plan.high_y - entry.core_height, state.floor + settings.window);

    if (settings.route == ROUTE_LOCAL) {
        ceiling = min(ceiling, state.cap);
    }

    uint y = lowest(candidate, entry, x, start, ceiling);

    return y == NONE ? NONE : y * settings.width + x;
}


// A thread is one column, or on the fallback route, which few candidates take, one
// chunk of columns: a thread per column would be millions of threads with nothing to
// do. A chunk thread writes its own lowest result, so the fallback needs no reduction.
void search(uint index) {
    bool chunked = settings.route == ROUTE_FALLBACK;
    uint columns = searched_columns();
    uint units = chunked ? (columns + SEARCH_CHUNK - 1) / SEARCH_CHUNK : columns;
    uint per_candidate = walked_orientations() * units;
    uint candidate = settings.candidate_first + index / per_candidate;

    if (candidate >= settings.candidate_end) {
        return;
    }

    CandidateState state = states[candidate];

    if (state.status != STATUS_RUNNING || state.placing != PLACING_NONE || !routed(state)) {
        return;
    }

    uint orientation = walked_orientation(state, (index % per_candidate) / units);
    uint unit = index % units;
    uint row = settings.results_offset + (candidate * settings.orientations + orientation) * settings.width;

    if (!chunked) {
        results[row + unit] = search_column(candidate, state, orientation, unit, columns);

        return;
    }

    uint best = NONE;

    for (uint offset = unit * SEARCH_CHUNK; offset < min(columns, unit * SEARCH_CHUNK + SEARCH_CHUNK); ++offset) {
        best = min(best, search_column(candidate, state, orientation, offset, columns));
    }

    results[minima_base() + (candidate * settings.orientations + orientation) * search_chunks() + unit] = best;
}


// The lowest result of one chunk of columns, written into the chunk minima
// after the column results, so the check reads a chunk and not every column.
void reduce(uint index) {
    uint columns = searched_columns();
    uint chunks = (columns + SEARCH_CHUNK - 1) / SEARCH_CHUNK;
    uint per_candidate = walked_orientations() * chunks;
    uint candidate = settings.candidate_first + index / per_candidate;

    if (candidate >= settings.candidate_end) {
        return;
    }

    CandidateState state = states[candidate];

    if (state.status != STATUS_RUNNING || state.placing != PLACING_NONE || !routed(state)) {
        return;
    }

    uint orientation = walked_orientation(state, (index % per_candidate) / chunks);
    uint chunk = index % chunks;
    uint row = settings.results_offset + (candidate * settings.orientations + orientation) * settings.width;
    uint last = min(columns, chunk * SEARCH_CHUNK + SEARCH_CHUNK);
    uint best = NONE;

    for (uint x = chunk * SEARCH_CHUNK; x < last; ++x) {
        best = min(best, results[row + x]);
    }

    results[minima_base() + (candidate * settings.orientations + orientation) * search_chunks() + chunk] = best;
}


// The window's best `(top edge, x, orientation)`, where the top edge is `y + core_height`:
// the row the placement would raise the skyline to, and not the row it starts on.
//
// Ranking on `y` alone ignores what a position costs, and with off-axis orientations that matters: an
// island rotated 45° fits into a notch one row lower than its axis-aligned form, wins on `y`, and
// then blocks far more area above it. Comparing top edges is still bottom-left within an orientation,
// since `core_height` is constant there, so only the choice between orientations changes.
//
// The early exit is approximate under this ranking, where it was exact under `y`: an orientation that
// found nothing below the window top could still have beaten the best result if it had been searched
// higher. The error is limited by the window, and this search is a heuristic that can stop at any time.
void check(uint candidate) {
    if (candidate >= settings.candidate_end) {
        return;
    }

    CandidateState state = states[candidate];

    if (state.status != STATUS_RUNNING || state.placing != PLACING_NONE || !routed(state)) {
        return;
    }

    uint chunks = (searched_columns() + SEARCH_CHUNK - 1) / SEARCH_CHUNK;
    uint best = NONE;
    uint best_rank = NONE;
    uint best_orientation = 0;

    for (uint walk = 0; walk < walked_orientations(); ++walk) {
        uint orientation = walked_orientation(state, walk);
        uint row = minima_base() + (candidate * settings.orientations + orientation) * search_chunks();
        uint height = step_entry(candidate, orientation).core_height;

        for (uint chunk = 0; chunk < chunks; ++chunk) {
            uint key = results[row + chunk];

            if (key == NONE) {
                continue;
            }

            uint rank = (key / settings.width + height) * settings.width + key % settings.width;

            if (rank < best_rank) {
                best = key;
                best_rank = rank;
                best_orientation = orientation;
            }
        }
    }

    if (best != NONE) {
        state.placing = PLACING_FOUND;
        state.x = best % settings.width;
        state.y = best / settings.width;
        state.orientation = best_orientation;
        states[candidate] = state;
    }
}


// Sends the fine search to where the coarse search found room, or everywhere if it found none. A
// coarse fit is a fine fit at the scaled position, so the fine search there cannot return empty.
void handoff(uint candidate) {
    if (candidate >= settings.candidate_end) {
        return;
    }

    CandidateState state = states[candidate];

    if (state.status != STATUS_RUNNING) {
        return;
    }

    if (state.placing == PLACING_FOUND) {
        state.route = ROUTE_LOCAL;
        state.center = state.x * COARSE;
        state.cap = state.y * COARSE;
        state.only = state.orientation;
    } else {
        state.route = ROUTE_FALLBACK;
        state.center = 0;
        state.cap = NONE;
        state.only = NONE;
    }

    state.placing = PLACING_NONE;
    states[candidate] = state;
}


// Takes what the windows found, or fails the candidate if the last window found nothing.
void pick(uint candidate) {
    if (candidate >= settings.candidate_end) {
        return;
    }

    CandidateState state = states[candidate];

    if (state.status != STATUS_RUNNING) {
        return;
    }

    if (state.placing != PLACING_FOUND) {
        state.placing = PLACING_NONE;
        state.status = STATUS_FAILED;
        state.failed_step = settings.step;
        states[candidate] = state;

        return;
    }

    ShapeEntry entry = step_entry(candidate, state.orientation);
    uint slot = (candidate * settings.step_count + settings.step) * STEP_WORDS;

    placements[slot] = state.orientation;
    placements[slot + 1] = state.x;
    placements[slot + 2] = state.y;

    state.placing = PLACING_TAKEN;
    state.placed += 1;
    state.box_min_x = min(state.box_min_x, state.x);
    state.box_min_y = min(state.box_min_y, state.y);
    state.box_max_x = max(state.box_max_x, state.x + entry.core_width);
    state.box_max_y = max(state.box_max_y, state.y + entry.core_height);

    states[candidate] = state;
}


// Rebuilds a column's run lengths from its blocked flags over `[bottom, top)`, from the top
// down, starting from the cell above. Nothing further below can change: a run length is capped
// at 127, so a cell more than 127 cells under the new block reads the same whatever is above it.
void recount(uint column, uint bottom, uint top) {
    uint free_count = 0;
    uint blocked_count = 0;

    if (top < settings.height) {
        uint above = read_cell(column, top);

        if ((above & BLOCKED) != 0) {
            blocked_count = above & LENGTH;
        } else {
            free_count = above;
        }
    }

    // One word at a time: read once, its cells rewritten locally, and written once. Rewriting one
    // byte at a time lost every other cell's value on the development card, for a reason that was
    // never found. This form has no read after a write to go wrong, and needs fewer loads.
    uint y = top;

    while (y > bottom) {
        uint word_index = (column + y - 1) / CELLS_PER_WORD;
        uint first_row = word_index * CELLS_PER_WORD - column;
        uint stop = max(bottom, first_row);
        uint word = cells[word_index];

        while (y > stop) {
            y -= 1;

            uint shift = (y - first_row) * CELL_BITS;
            uint value;

            if ((((word >> shift) & 0xff) & BLOCKED) != 0) {
                blocked_count = min(blocked_count + 1, CAPPED);
                free_count = 0;
                value = BLOCKED | blocked_count;
            } else {
                free_count = min(free_count + 1, CAPPED);
                blocked_count = 0;
                value = free_count;
            }

            word = (word & ~(0xffu << shift)) | (value << shift);
        }

        cells[word_index] = word;
    }
}


// One dilated column of the island just picked. Columns never share a word, so nothing here races.
void commit(uint index) {
    uint candidate = settings.candidate_first + index / settings.dilated_width;

    if (candidate >= settings.candidate_end) {
        return;
    }

    CandidateState state = states[candidate];

    if (state.placing != PLACING_TAKEN) {
        return;
    }

    ShapeEntry entry = step_entry(candidate, state.orientation);
    uint offset = index % settings.dilated_width;

    if (offset >= entry.dilated_width) {
        return;
    }

    int x = int(state.x) - int(entry.radius) + int(offset);

    if (x < 0 || x >= int(settings.width)) {
        return;
    }

    uint column = column_base(candidate, uint(x));
    uint first = shape_words[entry.dilated_columns + offset];
    uint last = shape_words[entry.dilated_columns + offset + 1];
    int lowest_row = int(settings.height);
    int highest_row = 0;

    for (uint run = first; run < last; run += DILATED_RUN_WORDS) {
        int bottom = max(int(state.y) - int(entry.radius) + int(shape_words[run]), 0);
        int top = min(int(state.y) - int(entry.radius) + int(shape_words[run] + shape_words[run + 1]),
                      int(settings.height));

        for (int y = bottom; y < top; ++y) {
            uint cell = column + uint(y);

            cells[cell / CELLS_PER_WORD] |= BLOCKED << ((cell % CELLS_PER_WORD) * CELL_BITS);
        }

        if (bottom < top) {
            lowest_row = min(lowest_row, bottom);
            highest_row = max(highest_row, top);
        }
    }

    if (lowest_row < highest_row) {
        recount(column, uint(max(lowest_row - int(CAPPED), 0)), uint(highest_row));
    }
}


void fill_bits(uint base_index, uint start, uint end) {
    uint x = start;

    while (x < end) {
        uint bit = x % WORD_BITS;
        uint count = min(WORD_BITS - bit, end - x);
        uint mask = count == WORD_BITS ? 0xffffffff : (((1u << count) - 1) << bit);

        row_bits[base_index + x / WORD_BITS] |= mask;
        x += count;
    }
}


// `Atlas::refresh`.
uint longest_free(uint base_index) {
    uint longest = 0;
    uint current = 0;

    for (uint index = 0; index < settings.words_per_row; ++index) {
        uint word = row_bits[base_index + index];
        uint bits = min(settings.width - index * WORD_BITS, WORD_BITS);

        if (word == 0) {
            current += bits;
            longest = max(longest, current);
            continue;
        }

        uint consumed = 0;

        while (consumed < bits) {
            uint remaining = word >> consumed;
            uint zeros = remaining == 0 ? bits - consumed : min(firstbitlow(remaining), bits - consumed);

            current += zeros;
            longest = max(longest, current);
            consumed += zeros;

            if (consumed >= bits) {
                break;
            }

            uint ones = min(firstbitlow(~(word >> consumed)), bits - consumed);

            current = 0;
            consumed += ones;
        }
    }

    return longest;
}


// One map row's bits and longest free run, after a commit changed it.
void rows(uint index) {
    uint candidate = settings.candidate_first + index / settings.dilated_height;

    if (candidate >= settings.candidate_end) {
        return;
    }

    CandidateState state = states[candidate];

    if (state.placing != PLACING_TAKEN) {
        return;
    }

    ShapeEntry entry = step_entry(candidate, state.orientation);
    uint offset = index % settings.dilated_height;

    if (offset >= entry.dilated_height) {
        return;
    }

    int target = int(state.y) - int(entry.radius) + int(offset);

    if (target < 0 || target >= int(settings.height)) {
        return;
    }

    uint row_base_index = settings.bits_offset + (candidate * settings.height + uint(target)) * settings.words_per_row;
    uint first = shape_words[entry.dilated_rows + offset];
    uint last = shape_words[entry.dilated_rows + offset + 1];

    for (uint run = first; run < last; run += DILATED_RUN_WORDS) {
        int start = max(int(state.x) - int(entry.radius) + int(shape_words[run]), 0);
        int end = min(int(state.x) - int(entry.radius) + int(shape_words[run] + shape_words[run + 1]),
                      int(settings.width));

        if (start < end) {
            fill_bits(row_base_index, uint(start), uint(end));
        }
    }

    uint longest = longest_free(row_base_index);

    row_free[settings.rows_offset + candidate * settings.height + uint(target)] = longest;
}


// One coarse column under the island just picked: every coarse cell that holds a cell of its dilated mask
// is blocked, and the column is recounted. `dilated_width` is how many coarse columns a mask can span.
void coarse_commit(uint index) {
    uint span = settings.dilated_width;
    uint candidate = settings.candidate_first + index / span;

    if (candidate >= settings.candidate_end) {
        return;
    }

    CandidateState state = states[candidate];

    if (state.placing != PLACING_TAKEN) {
        return;
    }

    ShapeEntry entry = step_entry(candidate, state.orientation);
    int left = int(state.x) - int(entry.radius);
    int bottom = int(state.y) - int(entry.radius);
    int coarse_x = max(left, 0) / int(COARSE) + int(index % span);

    if (coarse_x >= int(settings.width)) {
        return;
    }

    int fine_first = max(coarse_x * int(COARSE), left);
    int fine_end = min(coarse_x * int(COARSE) + int(COARSE), left + int(entry.dilated_width));
    int fine_top = int(settings.height * COARSE);
    uint column = column_base(candidate, uint(coarse_x));
    int lowest_row = int(settings.height);
    int highest_row = 0;

    for (int fine_x = fine_first; fine_x < fine_end; ++fine_x) {
        uint offset = uint(fine_x - left);
        uint first = shape_words[entry.dilated_columns + offset];
        uint last = shape_words[entry.dilated_columns + offset + 1];

        for (uint run = first; run < last; run += DILATED_RUN_WORDS) {
            int run_bottom = max(bottom + int(shape_words[run]), 0);
            int run_top = min(bottom + int(shape_words[run] + shape_words[run + 1]), fine_top);

            if (run_bottom >= run_top) {
                continue;
            }

            int coarse_bottom = run_bottom / int(COARSE);
            int coarse_top = (run_top - 1) / int(COARSE) + 1;

            for (int y = coarse_bottom; y < coarse_top; ++y) {
                uint cell = column + uint(y);

                cells[cell / CELLS_PER_WORD] |= BLOCKED << ((cell % CELLS_PER_WORD) * CELL_BITS);
            }

            lowest_row = min(lowest_row, coarse_bottom);
            highest_row = max(highest_row, coarse_top);
        }
    }

    if (lowest_row < highest_row) {
        recount(column, uint(max(lowest_row - int(CAPPED), 0)), uint(highest_row));
    }
}


// One coarse row under the island just picked, as `rows` does for a
// fine row. `dilated_height` is how many coarse rows a mask can span.
void coarse_rows(uint index) {
    uint span = settings.dilated_height;
    uint candidate = settings.candidate_first + index / span;

    if (candidate >= settings.candidate_end) {
        return;
    }

    CandidateState state = states[candidate];

    if (state.placing != PLACING_TAKEN) {
        return;
    }

    ShapeEntry entry = step_entry(candidate, state.orientation);
    int left = int(state.x) - int(entry.radius);
    int bottom = int(state.y) - int(entry.radius);
    int coarse_y = max(bottom, 0) / int(COARSE) + int(index % span);

    if (coarse_y >= int(settings.height)) {
        return;
    }

    int fine_first = max(coarse_y * int(COARSE), bottom);
    int fine_end = min(coarse_y * int(COARSE) + int(COARSE), bottom + int(entry.dilated_height));
    int fine_right = int(settings.width * COARSE);
    uint row_base_index =
        settings.bits_offset + (candidate * settings.height + uint(coarse_y)) * settings.words_per_row;

    for (int fine_y = fine_first; fine_y < fine_end; ++fine_y) {
        uint offset = uint(fine_y - bottom);
        uint first = shape_words[entry.dilated_rows + offset];
        uint last = shape_words[entry.dilated_rows + offset + 1];

        for (uint run = first; run < last; run += DILATED_RUN_WORDS) {
            int start = max(left + int(shape_words[run]), 0);
            int end = min(left + int(shape_words[run] + shape_words[run + 1]), fine_right);

            if (start < end) {
                fill_bits(row_base_index, uint(start) / COARSE, uint(end - 1) / COARSE + 1);
            }
        }
    }

    row_free[settings.rows_offset + candidate * settings.height + uint(coarse_y)] = longest_free(row_base_index);
}


void init(uint index) {
    uint candidate = settings.candidate_first + index / settings.width;

    if (candidate >= settings.candidate_end) {
        return;
    }

    uint x = index % settings.width;
    uint words = settings.column_cells / CELLS_PER_WORD;
    uint from = settings.base_offset + x * words;
    uint to = column_base(candidate, x) / CELLS_PER_WORD;

    for (uint word = 0; word < words; ++word) {
        cells[to + word] = base[from + word];
    }

    if (x == 0) {
        uint rows_from = settings.base_offset + settings.width * words;
        uint bits_from = rows_from + settings.height;
        uint bits_to = settings.bits_offset + candidate * settings.height * settings.words_per_row;

        for (uint row = 0; row < settings.height; ++row) {
            row_free[settings.rows_offset + candidate * settings.height + row] = base[rows_from + row];
        }

        for (uint word = 0; word < settings.height * settings.words_per_row; ++word) {
            row_bits[bits_to + word] = base[bits_from + word];
        }

        CandidateState state;
        state.status = STATUS_RUNNING;
        state.failed_step = 0;
        state.placing = 0;
        state.x = 0;
        state.y = 0;
        state.orientation = 0;
        state.placed = 0;
        state.floor = NONE;
        state.box_min_x = NONE;
        state.box_min_y = NONE;
        state.box_max_x = 0;
        state.box_max_y = 0;
        state.route = ROUTE_FALLBACK;
        state.cap = NONE;
        state.center = 0;
        state.only = NONE;

        states[candidate] = state;
    }
}


[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void main(uint3 id: SV_DispatchThreadID) {
    uint index = id.x;

    switch (settings.mode) {
    case MODE_INIT:
        init(index);
        break;
    case MODE_PRUNE:
        prune(index);
        break;
    case MODE_FLOOR:
        floor_of(settings.candidate_first + index);
        break;
    case MODE_SEARCH:
        search(index);
        break;
    case MODE_CHECK:
        check(settings.candidate_first + index);
        break;
    case MODE_PICK:
        pick(settings.candidate_first + index);
        break;
    case MODE_COMMIT:
        commit(index);
        break;
    case MODE_REDUCE:
        reduce(index);
        break;
    case MODE_HANDOFF:
        handoff(settings.candidate_first + index);
        break;
    case MODE_COARSE_COMMIT:
        coarse_commit(index);
        break;
    case MODE_COARSE_ROWS:
        coarse_rows(index);
        break;
    default:
        rows(index);
        break;
    }
}
