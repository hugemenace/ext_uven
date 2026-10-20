// ██╗   ██╗██╗   ██╗███████╗███╗   ██╗
// ██║   ██║██║   ██║██╔════╝████╗  ██║
// ██║   ██║██║   ██║█████╗  ██╔██╗ ██║
// ██║   ██║╚██╗ ██╔╝██╔══╝  ██║╚██╗██║
// ╚██████╔╝ ╚████╔╝ ███████╗██║ ╚████║
//  ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═══╝
// UVen: GPU UV packing and hardware ray-traced texture baking
// Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
// ~~~

use crate::math::vec2::Vec2;

#[derive(Clone, Copy, Debug)]
pub struct Aabb2 {
    pub minimum: Vec2,
    pub maximum: Vec2,
}

impl Aabb2 {
    pub fn empty() -> Self {
        Aabb2 {
            minimum: Vec2::new(f32::INFINITY, f32::INFINITY),
            maximum: Vec2::new(f32::NEG_INFINITY, f32::NEG_INFINITY),
        }
    }

    pub fn expand(&mut self, point: Vec2) {
        self.minimum = self.minimum.minimum(point);
        self.maximum = self.maximum.maximum(point);
    }

    pub fn size(&self) -> Vec2 {
        self.maximum - self.minimum
    }

    pub fn center(&self) -> Vec2 {
        (self.minimum + self.maximum) * 0.5
    }

    pub fn is_valid(&self) -> bool {
        self.minimum.is_finite()
            && self.maximum.is_finite()
            && self.minimum.x <= self.maximum.x
            && self.minimum.y <= self.maximum.y
    }
}

impl Default for Aabb2 {
    fn default() -> Self {
        Aabb2::empty()
    }
}
