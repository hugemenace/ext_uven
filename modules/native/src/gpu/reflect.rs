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

// What a pipeline must agree with, read from its shader for the tests: the workgroup size, the
// push constant block's size and the bindings from the compiled SPIR-V, and a `static const`
// from the Slang source. The SPIR-V reader only understands the instructions these need.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::gpu::Binding;
use crate::gpu::shaders::Shader;

const MAGIC: u32 = 0x0723_0203;
const HEADER_WORDS: usize = 5;
const OPCODE_MASK: u32 = 0xffff;
const WORD_COUNT_SHIFT: u32 = 16;

const OP_EXECUTION_MODE: u32 = 16;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_VARIABLE: u32 = 59;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_TYPE_ACCELERATION_STRUCTURE: u32 = 5341;

const EXECUTION_MODE_LOCAL_SIZE: u32 = 17;
const DECORATION_ARRAY_STRIDE: u32 = 6;
const DECORATION_BINDING: u32 = 33;
const DECORATION_OFFSET: u32 = 35;
const STORAGE_CLASS_PUSH_CONSTANT: u32 = 9;

const BITS_PER_BYTE: u32 = 8;

enum Type {
    Scalar(u32),
    Vector(u32, u32),
    Array(u32, u32),
    Struct(Vec<u32>),
    Pointer(u32, u32),
    AccelerationStructure,
}

pub struct Reflection {
    // `None` for a graphics stage, which has no workgroup.
    pub workgroup: Option<[u32; 3]>,
    pub push_constant_bytes: usize,
    // In binding order, starting at zero.
    pub bindings: Vec<Binding>,
}

#[derive(Default)]
struct Module {
    types: HashMap<u32, Type>,
    constants: HashMap<u32, u32>,
    strides: HashMap<u32, u32>,
    offsets: HashMap<(u32, u32), u32>,
    bindings: HashMap<u32, u32>,
    variables: Vec<(u32, u32, u32)>,
    workgroup: Option<[u32; 3]>,
}

impl Module {
    fn read(spirv: &[u8]) -> Module {
        let words: Vec<u32> = spirv
            .as_chunks::<{ size_of::<u32>() }>()
            .0
            .iter()
            .map(|&chunk| u32::from_le_bytes(chunk))
            .collect();

        assert_eq!(words.first(), Some(&MAGIC), "not SPIR-V");

        let mut module = Module::default();
        let mut index = HEADER_WORDS;

        while index < words.len() {
            let count = (words[index] >> WORD_COUNT_SHIFT) as usize;
            let operands = &words[index + 1..index + count];

            module.take(words[index] & OPCODE_MASK, operands);
            index += count;
        }

        module
    }

    fn take(&mut self, opcode: u32, operands: &[u32]) {
        match opcode {
            OP_EXECUTION_MODE if operands[1] == EXECUTION_MODE_LOCAL_SIZE => {
                self.workgroup = Some([operands[2], operands[3], operands[4]]);
            }
            OP_TYPE_INT | OP_TYPE_FLOAT => {
                self.types
                    .insert(operands[0], Type::Scalar(operands[1] / BITS_PER_BYTE));
            }
            OP_TYPE_VECTOR => {
                self.types.insert(operands[0], Type::Vector(operands[1], operands[2]));
            }
            OP_TYPE_ARRAY => {
                self.types.insert(operands[0], Type::Array(operands[1], operands[2]));
            }
            OP_TYPE_STRUCT => {
                self.types.insert(operands[0], Type::Struct(operands[1..].to_vec()));
            }
            OP_TYPE_POINTER => {
                self.types.insert(operands[0], Type::Pointer(operands[1], operands[2]));
            }
            OP_TYPE_ACCELERATION_STRUCTURE => {
                self.types.insert(operands[0], Type::AccelerationStructure);
            }
            OP_CONSTANT => {
                self.constants.insert(operands[1], operands[2]);
            }
            OP_VARIABLE => self.variables.push((operands[0], operands[1], operands[2])),
            OP_DECORATE if operands[1] == DECORATION_ARRAY_STRIDE => {
                self.strides.insert(operands[0], operands[2]);
            }
            OP_DECORATE if operands[1] == DECORATION_BINDING => {
                self.bindings.insert(operands[0], operands[2]);
            }
            OP_MEMBER_DECORATE if operands[2] == DECORATION_OFFSET => {
                self.offsets.insert((operands[0], operands[1]), operands[3]);
            }
            _ => {}
        }
    }

    fn size(&self, id: u32) -> usize {
        match &self.types[&id] {
            Type::Scalar(bytes) => *bytes as usize,
            Type::Vector(component, count) => self.size(*component) * *count as usize,
            Type::Array(element, length) => {
                let stride = self
                    .strides
                    .get(&id)
                    .map_or_else(|| self.size(*element), |&stride| stride as usize);

                stride * self.constants[length] as usize
            }
            Type::Struct(members) => members
                .iter()
                .enumerate()
                .map(|(member, &member_type)| self.offsets[&(id, member as u32)] as usize + self.size(member_type))
                .max()
                .unwrap_or(0),
            Type::Pointer(..) | Type::AccelerationStructure => panic!("type {id} has no size in a block"),
        }
    }

    fn pointee(&self, pointer: u32) -> (u32, u32) {
        match self.types[&pointer] {
            Type::Pointer(storage, pointee) => (storage, pointee),
            _ => panic!("type {pointer} is not a pointer"),
        }
    }
}

impl Reflection {
    pub fn of(shader: Shader) -> Reflection {
        let module = Module::read(shader.spirv);

        let push_constant_bytes = module
            .variables
            .iter()
            .find(|&&(_, _, storage)| storage == STORAGE_CLASS_PUSH_CONSTANT)
            .map_or(0, |&(pointer, _, _)| module.size(module.pointee(pointer).1));

        let mut bound: Vec<(u32, Binding)> = module
            .variables
            .iter()
            .filter_map(|&(pointer, variable, _)| {
                let binding = *module.bindings.get(&variable)?;
                let kind = match module.types[&module.pointee(pointer).1] {
                    Type::AccelerationStructure => Binding::AccelerationStructure,
                    _ => Binding::Storage,
                };

                Some((binding, kind))
            })
            .collect();

        bound.sort_by_key(|&(binding, _)| binding);

        for (index, &(binding, _)) in bound.iter().enumerate() {
            assert_eq!(binding, index as u32, "the bindings skip {index}");
        }

        Reflection {
            workgroup: module.workgroup,
            push_constant_bytes,
            bindings: bound.into_iter().map(|(_, kind)| kind).collect(),
        }
    }
}

// The value of `static const <type> <name> = <value>;` in a shader, with `file` relative to
// `src/shaders`. A `float` is read at single precision, so it compares equal to the `f32`
// the host declares. The value may be one literal, or one literal divided by another.
pub fn constant(file: &str, name: &str) -> f64 {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders").join(file);
    let source = fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));

    for line in source.lines() {
        let line = line.strip_prefix("public ").unwrap_or(line);
        let Some(declaration) = line.strip_prefix("static const ") else {
            continue;
        };
        let Some((declared, value)) = declaration.split_once(" = ") else {
            continue;
        };
        let Some((kind, declared_name)) = declared.split_once(' ') else {
            continue;
        };

        if declared_name == name {
            return evaluate(kind, value.trim_end_matches(';'));
        }
    }

    panic!("{file} declares no `{name}`");
}

fn evaluate(kind: &str, value: &str) -> f64 {
    if let Some((numerator, denominator)) = value.split_once(" / ") {
        return evaluate(kind, numerator) / evaluate(kind, denominator);
    }

    if kind == "float" {
        return f64::from(
            value
                .parse::<f32>()
                .unwrap_or_else(|_| panic!("`{value}` is not a float")),
        );
    }

    let parsed = match value.strip_prefix("0x") {
        Some(hex) => i64::from_str_radix(hex, 16),
        None => value.parse::<i64>(),
    };

    parsed.unwrap_or_else(|_| panic!("`{value}` is not an integer")) as f64
}
