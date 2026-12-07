use gpui::{
    App, Application, Bounds, TitlebarOptions, WindowBounds, WindowOptions, px, prelude::*, size,
};

use birefnet_ui::ui::Studio;

fn main() {
    birefnet_mlx::mlx::init_metal_tuning_env();
    Application::new().run(|cx: &mut App| {
        let bounds = Bounds::centered(None, size(px(1280.), px(840.)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("BiRefNet Studio".into()),
                    ..Default::default()
                }),
                window_min_size: Some(size(px(1000.), px(700.))),
                app_id: Some("dev.birefnet.studio".into()),
                ..Default::default()
            },
            |_, cx| cx.new(Studio::new),
        )
        .expect("open window");
        cx.activate(true);
    });
}
