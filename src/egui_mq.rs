//! egui on macroquad, for egui 0.38.
//!
//! This is egui-miniquad 0.16.0 (Fedor Logachev, Emil Ernerfeldt; <https://github.com/not-fl3/egui-miniquad>) and
//! egui-macroquad 0.17.3 (Ilya Sheprut; <https://github.com/optozorax/egui-macroquad>), both MIT OR Apache-2.0,
//! merged into one module and moved from egui 0.31 to 0.38; used here under MIT (notice below). Neither crate has
//! had a release since May 2025, and egui-macroquad pins egui 0.31. Porting HaiViz to eframe + glow, as HaiSlam's
//! hs-gui did, is the other way out; it was left for later (2026-12-11, Kaneo HV-2).
//!
//! What changed from the crates, besides the egui API:
//! - The frame is run with [`egui::Context::run_ui`]: panels exist only inside a `Ui` since egui 0.35, so [`ui`]
//!   hands its closure the root `Ui`.
//! - Only what HaiViz uses: egui's own textures (the font atlas), no user textures, no paint callbacks, no links.
//! - The clipboard goes through `arboard`, as HaiViz's own copies do (`set_clipboard` in `main.rs`): miniquad's
//!   X11 clipboard does not reach Wayland apps.
//! - Wheel deltas reach egui as one line per notch: egui-macroquad divided them by 90, which `main.rs` undid with
//!   a 90-fold `line_scroll_speed`.
//! - One thread-local instance instead of a `static mut` (refused in edition 2024).
//!
//! On each egui upgrade, compare with egui_glow's painter (`set_texture`, `paint_primitives`) and with the
//! `Event`, `RawInput` and `PlatformOutput` types.
//!
//! ```text
//! egui-miniquad:  @ 2020-2021 Fedor Logachev <not.fl3@gmail.com>
//! egui-macroquad: @ 2021-2021 Ilya Sheprut <optozorax@gmail.com>
//!
//! Permission is hereby granted, free of charge, to any person obtaining a
//! copy of this software and associated documentation files (the "Software"),
//! to deal in the Software without restriction, including without limitation
//! the rights to use, copy, modify, merge, publish, distribute, sublicense,
//! and/or sell copies of the Software, and to permit persons to whom the
//! Software is furnished to do so, subject to the following conditions:
//!
//! The above copyright notice and this permission notice shall be included in
//! all copies or substantial portions of the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//! IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//! FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
//! THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//! LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
//! FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
//! DEALINGS IN THE SOFTWARE.
//! ```

use std::cell::RefCell;

use egui::epaint::Vertex;
use macroquad::prelude::get_internal_gl;
use miniquad::{self as mq, RenderingBackend};

/// The egui context, its painter and the input collected from miniquad since the last frame.
struct Egui {
    ctx: egui::Context,
    input: egui::RawInput,
    native_dpi_scale: f32,
    painter: Painter,
    /// The last [`ui`] pass's shapes, waiting for [`draw`].
    shapes: Option<(Vec<egui::epaint::ClippedShape>, f32)>,
    textures_delta: egui::TexturesDelta,
    /// The modifier keys held, from the last key event (egui 0.38 takes them per event, not in `RawInput`).
    modifiers: egui::Modifiers,
    input_subscriber: usize,
}

thread_local! {
    static EGUI: RefCell<Option<Egui>> = const { RefCell::new(None) };
}

fn with_egui<R>(f: impl FnOnce(&mut Egui) -> R) -> R {
    EGUI.with_borrow_mut(|e| f(e.get_or_insert_with(Egui::new)))
}

/// Run one egui pass. `f` gets the root `Ui`, which covers the window: put panels into it. Call once a frame, then
/// [`draw`] after the scene.
pub fn ui(mut f: impl FnMut(&mut egui::Ui)) {
    with_egui(|e| e.run(&mut f));
}

/// Use the egui context outside a pass (fonts, styles, options).
pub fn cfg<R>(f: impl FnOnce(&egui::Context) -> R) -> R {
    with_egui(|e| f(&e.ctx))
}

/// Paint the last [`ui`] pass over whatever macroquad has drawn.
pub fn draw() {
    with_egui(|e| e.draw());
}

impl Egui {
    fn new() -> Self {
        let gl = unsafe { get_internal_gl() };
        let native_dpi_scale = mq::window::dpi_scale();
        let mut input = egui::RawInput::default();
        set_native_ppp(&mut input, native_dpi_scale);
        Self {
            ctx: egui::Context::default(),
            input,
            native_dpi_scale,
            painter: Painter::new(gl.quad_context),
            shapes: None,
            textures_delta: Default::default(),
            modifiers: Default::default(),
            input_subscriber: macroquad::input::utils::register_input_subscriber(),
        }
    }

    fn run(&mut self, f: &mut dyn FnMut(&mut egui::Ui)) {
        macroquad::input::utils::repeat_all_miniquad_input(self, self.input_subscriber);

        let dpi = mq::window::dpi_scale();
        if dpi != self.native_dpi_scale {
            self.native_dpi_scale = dpi;
            set_native_ppp(&mut self.input, dpi);
        }
        let (w, h) = mq::window::screen_size();
        let ppp = self.ctx.pixels_per_point();
        self.input.screen_rect = Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(w, h) / ppp,
        ));
        self.input.time = Some(mq::date::now());

        let out = self.ctx.run_ui(self.input.take(), |ui| f(ui));

        if self.shapes.is_some() {
            log::warn!("egui pass not drawn: call egui_mq::draw after egui_mq::ui");
        }
        self.shapes = Some((out.shapes, out.pixels_per_point));
        self.textures_delta.append(out.textures_delta);

        let egui::PlatformOutput {
            commands,
            cursor_icon,
            ..
        } = out.platform_output;
        for command in commands {
            match command {
                egui::OutputCommand::CopyText(text) => set_clipboard(text),
                egui::OutputCommand::OpenUrl(u) => log::warn!("no browser to open {}", u.url),
                egui::OutputCommand::CopyImage(_)
                | egui::OutputCommand::TextSelectionSettled(_) => {}
            }
        }
        match to_mq_cursor_icon(cursor_icon) {
            None if cursor_icon == egui::CursorIcon::None => mq::window::show_mouse(false),
            icon => {
                mq::window::show_mouse(true);
                mq::window::set_mouse_cursor(icon.unwrap_or(mq::CursorIcon::Default));
            }
        }
    }

    fn draw(&mut self) {
        let mut gl = unsafe { get_internal_gl() };
        // macroquad batches its own draws; they go first, under egui
        gl.flush();
        let Some((shapes, ppp)) = self.shapes.take() else {
            log::warn!("no egui pass to draw: call egui_mq::ui before egui_mq::draw");
            return;
        };
        let meshes = self.ctx.tessellate(shapes, ppp);
        self.painter
            .paint_and_update_textures(gl.quad_context, meshes, &self.textures_delta, ppp);
        self.textures_delta.clear();
    }

    fn pos(&self, x: f32, y: f32) -> egui::Pos2 {
        egui::pos2(x, y) / self.ctx.pixels_per_point()
    }
}

fn set_native_ppp(input: &mut egui::RawInput, dpi: f32) {
    let id = input.viewport_id;
    input
        .viewports
        .entry(id)
        .or_default()
        .native_pixels_per_point = Some(dpi);
}

/// HaiViz's clipboard (see `set_clipboard` in `main.rs`).
fn set_clipboard(text: String) {
    if let Err(e) = arboard::Clipboard::new().and_then(|mut c| c.set_text(text)) {
        log::error!("Could not copy to the clipboard: {e}");
    }
}

fn get_clipboard() -> Option<String> {
    arboard::Clipboard::new()
        .and_then(|mut c| c.get_text())
        .map_err(|e| log::error!("Could not paste from the clipboard: {e}"))
        .ok()
}

impl mq::EventHandler for Egui {
    fn update(&mut self) {}

    fn draw(&mut self) {}

    fn mouse_motion_event(&mut self, x: f32, y: f32) {
        let pos = self.pos(x, y);
        self.input.events.push(egui::Event::PointerMoved(pos));
    }

    fn mouse_wheel_event(&mut self, dx: f32, dy: f32) {
        self.input.events.push(egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: egui::vec2(dx, dy),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Unknown,
            modifiers: self.modifiers,
        });
    }

    fn mouse_button_down_event(&mut self, mb: mq::MouseButton, x: f32, y: f32) {
        self.pointer_button(mb, x, y, true);
    }

    fn mouse_button_up_event(&mut self, mb: mq::MouseButton, x: f32, y: f32) {
        self.pointer_button(mb, x, y, false);
    }

    fn char_event(&mut self, chr: char, _mods: mq::KeyMods, _repeat: bool) {
        let m = self.modifiers;
        if is_printable_char(chr) && !m.ctrl && !m.mac_cmd {
            self.input.events.push(egui::Event::Text(chr.to_string()));
        }
    }

    fn key_down_event(&mut self, keycode: mq::KeyCode, keymods: mq::KeyMods, _repeat: bool) {
        let modifiers = self.set_modifiers(keymods);
        let event = match keycode {
            mq::KeyCode::X if modifiers.command => Some(egui::Event::Cut),
            mq::KeyCode::C if modifiers.command => Some(egui::Event::Copy),
            mq::KeyCode::V if modifiers.command => get_clipboard().map(egui::Event::Paste),
            _ => egui_key(keycode).map(|key| key_event(key, true, modifiers)),
        };
        self.input.events.extend(event);
    }

    fn key_up_event(&mut self, keycode: mq::KeyCode, keymods: mq::KeyMods) {
        let modifiers = self.set_modifiers(keymods);
        if let Some(key) = egui_key(keycode) {
            self.input.events.push(key_event(key, false, modifiers));
        }
    }
}

impl Egui {
    /// Keep the modifiers of a key event, and tell egui when they change.
    fn set_modifiers(&mut self, keymods: mq::KeyMods) -> egui::Modifiers {
        let modifiers = egui_modifiers(keymods);
        if modifiers != self.modifiers {
            self.modifiers = modifiers;
            self.input
                .events
                .push(egui::Event::ModifiersChanged(modifiers));
        }
        modifiers
    }

    fn pointer_button(&mut self, mb: mq::MouseButton, x: f32, y: f32, pressed: bool) {
        let button = match mb {
            mq::MouseButton::Right => egui::PointerButton::Secondary,
            mq::MouseButton::Middle => egui::PointerButton::Middle,
            mq::MouseButton::Left | mq::MouseButton::Unknown => egui::PointerButton::Primary,
        };
        self.input.events.push(egui::Event::PointerButton {
            pos: self.pos(x, y),
            button,
            pressed,
            modifiers: self.modifiers,
        });
    }
}

fn key_event(key: egui::Key, pressed: bool, modifiers: egui::Modifiers) -> egui::Event {
    egui::Event::Key {
        key,
        physical_key: None,
        pressed,
        // egui sets this itself
        repeat: false,
        modifiers,
    }
}

fn is_printable_char(chr: char) -> bool {
    let private_use = ('\u{e000}'..='\u{f8ff}').contains(&chr)
        || ('\u{f0000}'..='\u{ffffd}').contains(&chr)
        || ('\u{100000}'..='\u{10fffd}').contains(&chr);
    !private_use && !chr.is_ascii_control()
}

fn egui_modifiers(m: mq::KeyMods) -> egui::Modifiers {
    let mac = cfg!(target_os = "macos");
    egui::Modifiers {
        alt: m.alt,
        ctrl: m.ctrl,
        shift: m.shift,
        mac_cmd: mac && m.logo,
        command: if mac { m.logo } else { m.ctrl },
    }
}

fn egui_key(key: mq::KeyCode) -> Option<egui::Key> {
    use egui::Key as E;
    use mq::KeyCode as K;
    Some(match key {
        K::Down => E::ArrowDown,
        K::Left => E::ArrowLeft,
        K::Right => E::ArrowRight,
        K::Up => E::ArrowUp,
        K::Escape => E::Escape,
        K::Tab => E::Tab,
        K::Backspace => E::Backspace,
        K::Enter => E::Enter,
        K::Space => E::Space,
        K::Insert => E::Insert,
        K::Delete => E::Delete,
        K::Home => E::Home,
        K::End => E::End,
        K::PageUp => E::PageUp,
        K::PageDown => E::PageDown,
        K::Key0 => E::Num0,
        K::Key1 => E::Num1,
        K::Key2 => E::Num2,
        K::Key3 => E::Num3,
        K::Key4 => E::Num4,
        K::Key5 => E::Num5,
        K::Key6 => E::Num6,
        K::Key7 => E::Num7,
        K::Key8 => E::Num8,
        K::Key9 => E::Num9,
        K::A => E::A,
        K::B => E::B,
        K::C => E::C,
        K::D => E::D,
        K::E => E::E,
        K::F => E::F,
        K::G => E::G,
        K::H => E::H,
        K::I => E::I,
        K::J => E::J,
        K::K => E::K,
        K::L => E::L,
        K::M => E::M,
        K::N => E::N,
        K::O => E::O,
        K::P => E::P,
        K::Q => E::Q,
        K::R => E::R,
        K::S => E::S,
        K::T => E::T,
        K::U => E::U,
        K::V => E::V,
        K::W => E::W,
        K::X => E::X,
        K::Y => E::Y,
        K::Z => E::Z,
        K::Comma => E::Comma,
        K::Backslash => E::Backslash,
        K::LeftBracket => E::OpenBracket,
        K::RightBracket => E::CloseBracket,
        K::GraveAccent => E::Backtick,
        K::Minus => E::Minus,
        K::Period => E::Period,
        K::Equal => E::Equals,
        K::Semicolon => E::Semicolon,
        _ => return None,
    })
}

fn to_mq_cursor_icon(icon: egui::CursorIcon) -> Option<mq::CursorIcon> {
    use egui::CursorIcon as C;
    use mq::CursorIcon as M;
    Some(match icon {
        C::Default => M::Default,
        C::PointingHand => M::Pointer,
        C::Text => M::Text,
        C::ResizeHorizontal | C::ResizeColumn | C::ResizeEast | C::ResizeWest => M::EWResize,
        C::ResizeVertical | C::ResizeRow | C::ResizeNorth | C::ResizeSouth => M::NSResize,
        C::ResizeNeSw | C::ResizeNorthEast | C::ResizeSouthWest => M::NESWResize,
        C::ResizeNwSe | C::ResizeNorthWest | C::ResizeSouthEast => M::NWSEResize,
        C::Help => M::Help,
        C::Wait | C::Progress => M::Wait,
        C::Crosshair => M::Crosshair,
        C::Move | C::AllScroll => M::Move,
        C::NotAllowed | C::NoDrop => M::NotAllowed,
        _ => return None,
    })
}

/// Draws egui's meshes with miniquad: egui-miniquad's painter, less the user textures and callbacks.
struct Painter {
    pipeline: mq::Pipeline,
    bindings: mq::Bindings,
    textures: std::collections::HashMap<egui::TextureId, mq::TextureId>,
}

impl Painter {
    fn new(ctx: &mut dyn RenderingBackend) -> Self {
        let shader = ctx
            .new_shader(
                mq::ShaderSource::Glsl {
                    vertex: shader::VERTEX,
                    fragment: shader::FRAGMENT,
                },
                shader::meta(),
            )
            .expect("egui shader");
        let pipeline = ctx.new_pipeline(
            &[mq::BufferLayout::default()],
            &[
                mq::VertexAttribute::new("a_pos", mq::VertexFormat::Float2),
                mq::VertexAttribute::new("a_tc", mq::VertexFormat::Float2),
                mq::VertexAttribute::new("a_srgba", mq::VertexFormat::Byte4),
            ],
            shader,
            mq::PipelineParams {
                // egui's colours are premultiplied
                color_blend: Some(mq::BlendState::new(
                    mq::Equation::Add,
                    mq::BlendFactor::One,
                    mq::BlendFactor::OneMinusValue(mq::BlendValue::SourceAlpha),
                )),
                cull_face: mq::CullFace::Nothing,
                ..Default::default()
            },
        );
        let vertex_buffer = ctx.new_buffer(
            mq::BufferType::VertexBuffer,
            mq::BufferUsage::Stream,
            mq::BufferSource::empty::<Vertex>(32 * 1024),
        );
        let index_buffer = ctx.new_buffer(
            mq::BufferType::IndexBuffer,
            mq::BufferUsage::Stream,
            mq::BufferSource::empty::<u16>(32 * 1024),
        );
        let white = ctx.new_texture_from_rgba8(1, 1, &[255, 255, 255, 255]);
        Self {
            pipeline,
            bindings: mq::Bindings {
                vertex_buffers: vec![vertex_buffer],
                index_buffer,
                images: vec![white],
            },
            textures: Default::default(),
        }
    }

    fn set_texture(
        &mut self,
        ctx: &mut dyn RenderingBackend,
        id: egui::TextureId,
        delta: &egui::epaint::ImageDelta,
    ) {
        let egui::ImageData::Color(image) = &delta.image;
        let [w, h] = image.resolution();
        let data: &[u8] = bytemuck::cast_slice(image.pixels());
        if let Some([x, y]) = delta.pos {
            match self.textures.get(&id) {
                Some(tex) => ctx.texture_update_part(*tex, x as _, y as _, w as _, h as _, data),
                None => log::error!("no egui texture {id:?} to update"),
            }
        } else {
            let filter = |f| match f {
                egui::TextureFilter::Nearest => mq::FilterMode::Nearest,
                egui::TextureFilter::Linear => mq::FilterMode::Linear,
            };
            let params = mq::TextureParams {
                format: mq::TextureFormat::RGBA8,
                wrap: mq::TextureWrap::Clamp,
                min_filter: filter(delta.options.minification),
                mag_filter: filter(delta.options.magnification),
                width: w as _,
                height: h as _,
                ..Default::default()
            };
            let tex = ctx.new_texture_from_data_and_format(data, params);
            if let Some(old) = self.textures.insert(id, tex) {
                ctx.delete_texture(old);
            }
        }
    }

    fn paint_and_update_textures(
        &mut self,
        ctx: &mut dyn RenderingBackend,
        primitives: Vec<egui::ClippedPrimitive>,
        delta: &egui::TexturesDelta,
        ppp: f32,
    ) {
        for (id, image_deltas) in &delta.set {
            for image_delta in image_deltas {
                self.set_texture(ctx, *id, image_delta);
            }
        }
        self.paint(ctx, primitives, ppp);
        for id in &delta.free {
            if let Some(tex) = self.textures.remove(id) {
                ctx.delete_texture(tex);
            }
        }
    }

    fn paint(
        &mut self,
        ctx: &mut dyn RenderingBackend,
        primitives: Vec<egui::ClippedPrimitive>,
        ppp: f32,
    ) {
        ctx.begin_default_pass(mq::PassAction::Nothing);
        ctx.apply_pipeline(&self.pipeline);
        let (w, h) = mq::window::screen_size();
        ctx.apply_uniforms(mq::UniformsSource::table(&shader::Uniforms {
            u_screen_size: (w / ppp, h / ppp),
        }));
        for egui::ClippedPrimitive {
            clip_rect,
            primitive,
        } in primitives
        {
            match primitive {
                egui::epaint::Primitive::Mesh(mesh) => self.paint_mesh(ctx, clip_rect, mesh, ppp),
                egui::epaint::Primitive::Callback(_) => {
                    log::warn!("egui paint callbacks are not supported")
                }
                // from a `Shape::Clear`, which HaiViz does not paint: it would punch a hole through the 3D view
                egui::epaint::Primitive::Clear(_) => {
                    log::warn!("egui clear shapes are not supported")
                }
            }
        }
        ctx.end_render_pass();
    }

    fn paint_mesh(
        &mut self,
        ctx: &mut dyn RenderingBackend,
        clip: egui::Rect,
        mesh: egui::epaint::Mesh,
        ppp: f32,
    ) {
        let (w, h) = mq::window::screen_size();
        // the clip rect in physical pixels, inside the window
        let x0 = (ppp * clip.min.x).clamp(0.0, w);
        let y0 = (ppp * clip.min.y).clamp(0.0, h);
        let x1 = (ppp * clip.max.x).clamp(x0, w);
        let y1 = (ppp * clip.max.y).clamp(y0, h);
        let (x0, y0, x1, y1) = (
            x0.round() as i32,
            y0.round() as i32,
            x1.round() as i32,
            y1.round() as i32,
        );
        // miniquad's indices are u16
        for mesh in mesh.split_to_u16() {
            debug_assert!(mesh.is_valid());
            let Some(tex) = self.textures.get(&mesh.texture_id) else {
                log::error!("no egui texture {:?}", mesh.texture_id);
                continue;
            };
            self.bindings.images[0] = *tex;
            let vb = &mut self.bindings.vertex_buffers[0];
            if ctx.buffer_size(*vb) < std::mem::size_of_val(mesh.vertices.as_slice()) {
                ctx.delete_buffer(*vb);
                *vb = ctx.new_buffer(
                    mq::BufferType::VertexBuffer,
                    mq::BufferUsage::Stream,
                    mq::BufferSource::empty::<Vertex>(mesh.vertices.len()),
                );
            }
            ctx.buffer_update(*vb, mq::BufferSource::slice(&mesh.vertices));
            let ib = &mut self.bindings.index_buffer;
            if ctx.buffer_size(*ib) < std::mem::size_of_val(mesh.indices.as_slice()) {
                ctx.delete_buffer(*ib);
                *ib = ctx.new_buffer(
                    mq::BufferType::IndexBuffer,
                    mq::BufferUsage::Stream,
                    mq::BufferSource::empty::<u16>(mesh.indices.len()),
                );
            }
            ctx.buffer_update(*ib, mq::BufferSource::slice(&mesh.indices));
            ctx.apply_scissor_rect(x0, h as i32 - y1, x1 - x0, y1 - y0);
            ctx.apply_bindings(&self.bindings);
            ctx.draw(0, mesh.indices.len() as i32, 1);
        }
    }
}

mod shader {
    use miniquad::{ShaderMeta, UniformBlockLayout, UniformDesc, UniformType};

    pub const VERTEX: &str = r#"
    #version 100
    uniform vec2 u_screen_size;

    attribute vec2 a_pos;
    attribute vec2 a_tc;
    attribute vec4 a_srgba;

    varying vec2 v_tc;
    varying vec4 v_rgba_in_gamma;

    void main() {
        gl_Position = vec4(
            2.0 * a_pos.x / u_screen_size.x - 1.0,
            1.0 - 2.0 * a_pos.y / u_screen_size.y,
            0.0,
            1.0);
        v_rgba_in_gamma = a_srgba / 255.0;
        v_tc = a_tc;
    }
    "#;

    // as egui_glow: the colours are multiplied in gamma space, which is what makes text look right
    pub const FRAGMENT: &str = r#"
    #version 100
    uniform sampler2D u_sampler;
    precision highp float;

    varying vec2 v_tc;
    varying vec4 v_rgba_in_gamma;

    void main() {
        vec4 texture_in_gamma = texture2D(u_sampler, v_tc);
        gl_FragColor = v_rgba_in_gamma * texture_in_gamma;
    }
    "#;

    pub fn meta() -> ShaderMeta {
        ShaderMeta {
            images: vec!["u_sampler".to_string()],
            uniforms: UniformBlockLayout {
                uniforms: vec![UniformDesc::new("u_screen_size", UniformType::Float2)],
            },
        }
    }

    #[repr(C)]
    pub struct Uniforms {
        pub u_screen_size: (f32, f32),
    }
}
