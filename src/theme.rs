//! The look of HaiSlam's hs-gui (HS-9), copied from `haislam/crates/hs-gui/src/theme.rs` with only this header and
//! the `use` of egui changed (HaiViz has egui directly, not through eframe), so the GUIs look alike and a later
//! change to one can be diffed into the other. Sizes, table colours and the status colours, each in a dark and a
//! light version. No theme crate, and one look on every OS.
//!
//! - [`install`] sets egui's dark and light styles once at start; the side panel's [`mode_switch`] flips between
//!   them. HaiViz has no eframe to save the choice, so `main.rs` keeps it in a file of its own (`theme_file`).
//! - [`Tone`] is a status colour with a dark and a light version. Code keeps tones and egui resolves them when it
//!   draws (`RichText::color(GREEN)` takes any `Into<Color32>`), so a switch recolours text that was set before it.
//!   [`begin_frame`] tells the tones which mode the frame draws in.
//! - The 3D view keeps the background the user picked in both modes, as hs-gui's 3D views stay dark; what
//!   macroquad draws over it never goes through the theme.

use std::sync::atomic::{AtomicBool, Ordering};

use egui::{Color32, Theme};

/// How much taller than egui's defaults buttons, check boxes, drop-downs, text fields and table rows are (px).
/// egui 0.38: `interact_size.y` 20, `button_padding.y` 2; hs-gui's tables used 18 px rows under a 20 px header.
pub const TALLER: f32 = 4.0;
/// A table row of text (`TableBuilder::body().rows`).
pub const ROW: f32 = 18.0 + TALLER;
/// A table's header row (`TableBuilder::header`).
pub const HEADER: f32 = 20.0 + TALLER;

/// The mode the frame being drawn uses; true until the first [`begin_frame`], and in tests.
static DARK: AtomicBool = AtomicBool::new(true);

/// A status colour with a version for each mode. The light versions are darker so text keeps a contrast of at
/// least 4.5:1 on the light panels (gray 248).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tone {
    dark: Color32,
    light: Color32,
}

impl Tone {
    pub const fn new(dark: Color32, light: Color32) -> Self {
        Self { dark, light }
    }

    /// The version for the mode the frame draws in.
    pub fn get(self) -> Color32 {
        if DARK.load(Ordering::Relaxed) {
            self.dark
        } else {
            self.light
        }
    }

    /// The dark-mode version, whatever the mode: for what is painted over the 3D views, the section panel and
    /// the map, which stay dark.
    pub const fn on_dark(self) -> Color32 {
        self.dark
    }
}

impl From<Tone> for Color32 {
    fn from(t: Tone) -> Self {
        t.get()
    }
}

const fn rgb(r: u8, g: u8, b: u8) -> Color32 {
    Color32::from_rgb(r, g, b)
}

/// Done, valid, in force.
pub const GREEN: Tone = Tone::new(rgb(110, 200, 120), rgb(20, 125, 40));
/// Needs a look: stale, unsaved, a stand-in.
pub const YELLOW: Tone = Tone::new(rgb(230, 190, 80), rgb(150, 100, 0));
/// Failed, refused, missing.
pub const RED: Tone = Tone::new(rgb(235, 100, 90), rgb(190, 40, 30));
/// Running, information.
pub const BLUE: Tone = Tone::new(rgb(110, 170, 240), rgb(30, 95, 190));
/// Not run, nothing to say.
pub const GREY: Tone = Tone::new(rgb(140, 140, 140), rgb(110, 110, 110));
/// A second kind of information (a queued run, a new bbox).
pub const CYAN: Tone = Tone::new(rgb(60, 220, 240), rgb(0, 120, 140));
/// Worse than a check, short of a failure (auto-rejected).
pub const ORANGE: Tone = Tone::new(rgb(240, 150, 70), rgb(185, 85, 0));
/// Plain text that stands out from the weak text (egui's `LIGHT_GRAY` in dark mode).
pub const PLAIN: Tone = Tone::new(Color32::LIGHT_GRAY, rgb(40, 40, 40));

/// Relative luminance (WCAG) of an sRGB colour.
fn luminance(c: Color32) -> f32 {
    let l = egui::Rgba::from(c);
    0.2126 * l.r() + 0.7152 * l.g() + 0.0722 * l.b()
}

/// The darkest luminance text may have on the light panels (gray 248, luminance 0.94) and still reach 4.5:1:
/// (0.94 + 0.05) / 4.5 - 0.05, with a little room.
const LIGHT_TEXT_MAX_LUMINANCE: f32 = 0.165;

/// A colour that means something in the data (a residual ramp, a class) as text on the panels: unchanged in dark
/// mode; in light mode darkened, keeping its hue, until it reads on the light panels.
pub fn readable(c: Color32) -> Color32 {
    if DARK.load(Ordering::Relaxed) {
        c
    } else {
        darkened(c)
    }
}

/// [`readable`]'s light-mode colour.
fn darkened(c: Color32) -> Color32 {
    let l = luminance(c);
    if l <= LIGHT_TEXT_MAX_LUMINANCE {
        return c;
    }
    let k = LIGHT_TEXT_MAX_LUMINANCE / l;
    let lin = egui::Rgba::from(c);
    Color32::from(egui::Rgba::from_rgb(lin.r() * k, lin.g() * k, lin.b() * k))
}

/// At start: hs-gui's sizes and table colours on both of egui's styles, and dark mode unless the user chose a
/// mode before (egui saves `theme_preference` with eframe's persistence; it is `System` only on a first start).
pub fn install(ctx: &egui::Context) {
    for theme in [Theme::Dark, Theme::Light] {
        ctx.style_mut_of(theme, |s| style(s, theme));
    }
    if ctx.options(|o| o.theme_preference) == egui::ThemePreference::System {
        ctx.set_theme(egui::ThemePreference::Dark);
    }
}

fn style(s: &mut egui::Style, theme: Theme) {
    let sp = &mut s.spacing;
    sp.interact_size.y = 20.0 + TALLER;
    sp.button_padding.y = 2.0 + TALLER / 2.0;
    // stripes and headers egui leaves at a barely visible tint (`faint_bg_color`)
    let (stripe, header) = match theme {
        Theme::Dark => (Color32::from_gray(34), Color32::from_gray(44)),
        Theme::Light => (Color32::from_gray(238), Color32::from_gray(226)),
    };
    let v = &mut s.visuals;
    v.table.stripe_fill = Some(stripe);
    v.table.header_fill = header;
    v.grid.stripe_fill = Some(stripe);
}

/// At the start of every frame, before any page draws: which mode the [`Tone`]s resolve to.
pub fn begin_frame(ctx: &egui::Context) {
    DARK.store(ctx.theme() == Theme::Dark, Ordering::Relaxed);
}

/// The symbols on either side of [`mode_switch`]'s track (both in egui's default fonts; a test checks).
const MOON: &str = "🌙";
const SUN: &str = "☀";

/// The top bar's dark/light switch: a toggle with a moon on its left and a sun on its right, its knob on the side
/// of the mode in force. A click on the track flips the mode; a click on the moon or the sun picks that mode.
pub fn mode_switch(ui: &mut egui::Ui) {
    let dark = ui.ctx().theme() == Theme::Dark;
    let track_h = ui.spacing().interact_size.y - 6.0;
    let track = egui::vec2(2.0 * track_h, track_h);
    let (icon_w, gap) = (18.0, 3.0);
    let size = egui::vec2(track.x + 2.0 * (icon_w + gap), ui.spacing().interact_size.y);
    let (rect, mut resp) = ui.allocate_exact_size(size, egui::Sense::click());
    let track_rect = egui::Rect::from_center_size(rect.center(), track);
    if resp.clicked() {
        let to_dark = match resp.interact_pointer_pos() {
            Some(p) if p.x < track_rect.left() => true,
            Some(p) if p.x > track_rect.right() => false,
            // the track, or the keyboard
            _ => !dark,
        };
        if to_dark != dark {
            ui.ctx()
                .set_theme(if to_dark { Theme::Dark } else { Theme::Light });
            resp.mark_changed();
        }
    }
    let enabled = ui.is_enabled();
    resp.widget_info(|| {
        egui::WidgetInfo::selected(egui::Role::Switch, enabled, !dark, "light mode")
    });
    if ui.is_rect_visible(rect) {
        // 0 = knob left (dark), 1 = knob right (light), sliding between them after a switch
        let t = ui.ctx().animate_bool_responsive(resp.id, !dark);
        let v = ui.visuals();
        let w = v.widgets.style(&resp);
        let p = ui.painter();
        let r = track_h / 2.0;
        p.rect(
            track_rect.expand(w.expansion),
            r,
            w.bg_fill,
            w.bg_stroke,
            egui::StrokeKind::Inside,
        );
        let x = egui::lerp((track_rect.left() + r)..=(track_rect.right() - r), t);
        p.circle_filled(
            egui::pos2(x, track_rect.center().y),
            0.7 * r,
            w.fg_stroke.color,
        );
        let (on, off) = (v.strong_text_color(), v.weak_text_color());
        let font = egui::FontId::proportional(15.0);
        let y = rect.center().y;
        let (moon, sun) = if dark { (on, off) } else { (off, on) };
        p.text(
            egui::pos2(rect.left() + icon_w / 2.0, y),
            egui::Align2::CENTER_CENTER,
            MOON,
            font.clone(),
            moon,
        );
        p.text(
            egui::pos2(rect.right() - icon_w / 2.0, y),
            egui::Align2::CENTER_CENTER,
            SUN,
            font,
            sun,
        );
    }
    resp.on_hover_text(if dark {
        "dark mode: click for light"
    } else {
        "light mode: click for dark"
    });
}

/// Draw `add` with the dark style whatever the mode: the map, which keeps its dark background like the 3D views.
pub fn dark_scope<R>(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    let dark = ui.ctx().style_of(Theme::Dark).visuals.clone();
    ui.scope(|ui| {
        *ui.visuals_mut() = dark;
        add(ui)
    })
    .inner
}

#[cfg(test)]
mod tests {
    use super::*;

    /// WCAG contrast ratio of two sRGB colours.
    fn contrast(a: Color32, b: Color32) -> f32 {
        let (x, y) = (luminance(a), luminance(b));
        (x.max(y) + 0.05) / (x.min(y) + 0.05)
    }

    #[test]
    fn tones_read_on_both_panels() {
        let dark_panel = egui::Visuals::dark().panel_fill;
        let light_panel = egui::Visuals::light().panel_fill;
        for (name, t) in [
            ("GREEN", GREEN),
            ("YELLOW", YELLOW),
            ("RED", RED),
            ("BLUE", BLUE),
            ("GREY", GREY),
            ("CYAN", CYAN),
            ("ORANGE", ORANGE),
            ("PLAIN", PLAIN),
        ] {
            let d = contrast(t.dark, dark_panel);
            let l = contrast(t.light, light_panel);
            assert!(d >= 4.5, "{name} dark {d:.2}");
            assert!(l >= 4.5, "{name} light {l:.2}");
        }
    }

    #[test]
    fn switch_symbols_are_in_the_default_fonts() {
        let ctx = egui::Context::default();
        ctx.run_ui(Default::default(), |_| {})
            .drop_without_applying_deltas();
        let font = egui::FontId::proportional(15.0);
        for s in [MOON, SUN] {
            assert!(
                ctx.fonts_mut(|f| f.has_glyphs(&font, s)),
                "{s} has no glyph"
            );
        }
    }

    #[test]
    fn darkened_reads_on_light_and_keeps_the_hue() {
        let light_panel = egui::Visuals::light().panel_fill;
        let (r, w, b) = (
            darkened(Color32::from_rgb(255, 230, 30)),
            darkened(Color32::WHITE),
            darkened(Color32::from_rgb(20, 40, 160)),
        );
        assert!(contrast(r, light_panel) >= 4.5, "{r:?}");
        assert!(r.r() > r.b() && r.g() > r.b(), "keeps the hue: {r:?}");
        assert!(contrast(w, light_panel) >= 4.5, "{w:?}");
        assert_eq!(b, Color32::from_rgb(20, 40, 160), "dark enough already");
    }
}
