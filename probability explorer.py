from time import monotonic
import tkinter as tk
from tkinter import ttk

import numpy as snoopy


def expectedvalue():
    rng = snoopy.random.default_rng(7)
    p = 3 / 32
    ev = p * 1 + (1 - p) * (-1)

    def simulate_pnl(rng, p):
        spins = rng.random((1000, 1000))
        return snoopy.where(spins < p, 1, -1)

    def get_paths(pnl):
        return pnl.cumsum(axis=1)

    def get_casino_pnl(pnl):
        return -pnl.sum()

    pnl = simulate_pnl(rng, p)
    paths = get_paths(pnl)
    casino = get_casino_pnl(pnl)

    print("-----------------------------------")
    print(f"Probability of winning: {p:.2%}")
    print(f"Probability of losing: {1 - p:.2%}")
    print(f"Expected player return per spin: {ev:.4f} units")
    print(f"Total simulated spins: {pnl.size:,}")
    print(f"Total casino profit: {casino:,} units")


def coinflips():
    rng = snoopy.random.default_rng(52)
    heads = rng.random(1000) < 0.5

    step = snoopy.where(heads, 1, -1)
    price = 100 + step.cumsum()

    p = 19 / 37
    drift = p * 1 + (1 - p) * (-1)

    up = rng.random((1000, 4000)) < p
    walks = snoopy.where(up, 1, -1).cumsum(axis=1)

    below = (walks < 0).mean(axis=0)

    print("\n-----------------------------------")
    print(f"Starting price: 100")
    print(f"Number of steps: {len(step):,}")
    print(f"Highest observed price: {price.max()}")
    print(f"Lowest observed price: {price.min()}")
    print(f"Final price: {price[-1]}")

    print("\n-----------------------------------")
    print(f"Probability of moving up: {p:.2%}")
    print(f"Probability of moving down: {1 - p:.2%}")
    print(f"Expected price change per step: {drift:+.4f}")
    print(f"Number of simulated paths: {walks.shape[0]:,}")
    print(f"Steps per path: {walks.shape[1]:,}")

    print("\nPercentage of paths below their starting value:")
    print(f"After 25 steps: {below[24]:.2%}")
    print(f"After 1,000 steps: {below[999]:.2%}")
    print(f"After 4,000 steps: {below[3999]:.2%}")


# The console examples above can also run independently with --console.
PATH_COUNT = 1000
STEP_COUNT = 4000
SAMPLE_COUNT = 12
PLAYBACK_SECONDS = 5

BACKGROUND = "#191a18"
CONTROL = "#262723"
RULE = "#3e403a"
TEXT = "#ebe8df"
MUTED = "#b1b5ac"
GOLD = "#e0b679"
PATH = "#a0aba4"
UI_FONT = ("Segoe UI", 10)
NUMBER_FONT = ("Consolas", 10)


def simulate_walks(draws, probability):
    """Turn uniform draws into +1 or -1 steps, then measure each point in time."""
    steps = snoopy.where(draws < probability, 1, -1)
    walks = steps.cumsum(axis=1)
    sample_paths = snoopy.pad(walks[:SAMPLE_COUNT], ((0, 0), (1, 0)))
    below_start = snoopy.r_[0, (walks < 0).mean(axis=0)]
    mean_change = snoopy.r_[0, walks.mean(axis=0)]
    return sample_paths, below_start, mean_change


def open_tk_window():
    try:
        return tk.Tk()
    except tk.TclError as error:
        import os
        import sys
        from pathlib import Path

        if os.name != "nt" or "Can't find a usable" not in str(error):
            raise

        # Use Windows extended paths if Tcl cannot resolve its usual library paths.
        tcl_root = Path(sys.base_prefix) / "tcl"
        tcl_library = tcl_root / f"tcl{tk.TclVersion}"
        tk_library = tcl_root / f"tk{tk.TkVersion}"
        if not (tcl_library / "init.tcl").is_file() or not (tk_library / "tk.tcl").is_file():
            raise

        os.environ["TCL_LIBRARY"] = "//?/" + tcl_library.as_posix()
        os.environ["TK_LIBRARY"] = "//?/" + tk_library.as_posix()
        return tk.Tk()


class DriftLab:
    def __init__(self, root):
        self.root = root
        self.rng = snoopy.random.default_rng(52)
        self.draws = self.rng.random((PATH_COUNT, STEP_COUNT))
        self.steps = snoopy.arange(STEP_COUNT + 1)
        self.probability = tk.DoubleVar(master=root, value=0.5)
        self.timeline = tk.DoubleVar(master=root, value=STEP_COUNT)
        self.current_step = STEP_COUNT
        self.simulation_job = None
        self.playback_job = None

        root.title("Drift Lab")
        root.configure(background=RULE, padx=1, pady=1)
        width = min(960, root.winfo_screenwidth() - 64)
        height = min(690, root.winfo_screenheight() - 80)
        root.geometry(f"{width}x{height}+32+28")
        root.overrideredirect(True)

        self.configure_styles()
        self.build_title_bar()
        body = tk.Frame(root, bg=BACKGROUND, padx=16, pady=10)
        body.pack(fill="both", expand=True)
        controls_width = self.build_controls(body)
        self.build_footer(body)
        self.build_plots(body)
        root.minsize(min(width, max(620, controls_width + 34)), min(height, 485))

        self.probability.trace_add("write", self.probability_changed)
        self.update_probability_labels()
        self.run_simulation()

    def configure_styles(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "Lab.TButton", font=UI_FONT, foreground=TEXT, background=CONTROL,
            bordercolor=RULE, lightcolor=CONTROL, darkcolor=CONTROL,
            focuscolor=GOLD, padding=(7, 4),
        )
        style.map(
            "Lab.TButton",
            foreground=[("selected", GOLD)],
            background=[("pressed", RULE), ("active", "#33352e")],
            bordercolor=[("selected", GOLD)],
        )
        style.configure("Window.Lab.TButton", background=BACKGROUND, padding=(7, 2))
        style.configure(
            "Lab.Horizontal.TScale", background=MUTED, troughcolor=CONTROL, bordercolor=RULE,
            lightcolor=MUTED, darkcolor=MUTED, sliderlength=13,
        )
        style.map("Lab.Horizontal.TScale", background=[("active", TEXT)])
        style.configure("Lab.TSizegrip", background=BACKGROUND)

    def build_title_bar(self):
        bar = tk.Frame(self.root, bg=BACKGROUND, padx=12, pady=5)
        bar.pack(fill="x")
        title = tk.Label(bar, text="Drift Lab", bg=BACKGROUND, fg=TEXT, font=("Segoe UI", 12, "bold"))
        title.pack(side="left")
        ttk.Button(bar, text="Close", command=self.root.destroy, style="Window.Lab.TButton").pack(side="right")
        ttk.Button(bar, text="Minimize", command=self.minimize, style="Window.Lab.TButton").pack(side="right", padx=5)
        tk.Frame(self.root, bg=RULE, height=1).pack(fill="x")

        for widget in (bar, title):
            widget.bind("<ButtonPress-1>", self.grab_window)
            widget.bind("<B1-Motion>", self.move_window)
        self.root.bind("<Map>", self.restore_title_bar)
        self.root.bind("<Escape>", lambda _event: self.pause())

    def grab_window(self, event):
        self.drag_x = event.x_root - self.root.winfo_x()
        self.drag_y = event.y_root - self.root.winfo_y()

    def move_window(self, event):
        x = event.x_root - self.drag_x
        y = event.y_root - self.drag_y
        self.root.geometry(f"+{x}+{y}")

    def minimize(self):
        self.pause()
        self.root.overrideredirect(False)
        self.root.iconify()

    def restore_title_bar(self, event):
        if event.widget is self.root:
            self.root.overrideredirect(True)

    def build_controls(self, parent):
        controls = tk.Frame(parent, bg=BACKGROUND)
        controls.pack(fill="x")
        controls.columnconfigure(2, weight=1, minsize=95)
        tk.Label(
            controls, text="Chance of +1 (p)", bg=BACKGROUND, fg=TEXT, font=UI_FONT,
        ).grid(row=0, column=0, sticky="w")
        self.chance_label = tk.Label(
            controls, width=8, anchor="e", bg=BACKGROUND, fg=TEXT, font=NUMBER_FONT,
        )
        self.chance_label.grid(row=0, column=1, padx=(0, 9))
        ttk.Scale(
            controls, from_=0, to=1, variable=self.probability, orient="horizontal",
            style="Lab.Horizontal.TScale", takefocus=True,
        ).grid(row=0, column=2, sticky="ew", padx=(0, 12))

        self.presets = []
        for column, (caption, probability) in enumerate(
            (("3/32", 3 / 32), ("1/2", 0.5), ("19/37", 19 / 37)), start=3,
        ):
            button = ttk.Button(
                controls, text=caption, width=5, style="Lab.TButton",
                command=lambda p=probability: self.probability.set(p),
            )
            button.grid(row=0, column=column, padx=(0, 4))
            self.presets.append((probability, button))

        ttk.Button(
            controls, text="New sample", command=self.new_sample, style="Lab.TButton",
        ).grid(row=0, column=6, padx=(6, 0))

        self.step_note = tk.Label(parent, bg=BACKGROUND, fg=MUTED, font=UI_FONT)
        self.step_note.pack(anchor="w", pady=(5, 0))
        controls.update_idletasks()
        return controls.winfo_reqwidth()

    def build_footer(self, parent):
        footer = tk.Frame(parent, bg=BACKGROUND)
        footer.pack(side="bottom", fill="x")
        tk.Frame(footer, bg=RULE, height=1).pack(fill="x", pady=(0, 7))

        playback = tk.Frame(footer, bg=BACKGROUND)
        playback.pack(fill="x")
        self.play_button = ttk.Button(
            playback, text="Replay", width=7, style="Lab.TButton", command=self.toggle_playback,
        )
        self.play_button.pack(side="left", padx=(0, 10))
        ttk.Scale(
            playback, from_=0, to=STEP_COUNT, variable=self.timeline, command=self.seek,
            orient="horizontal", style="Lab.Horizontal.TScale", takefocus=True,
        ).pack(side="left", fill="x", expand=True)
        self.step_label = tk.Label(
            playback, width=14, bg=BACKGROUND, fg=TEXT, anchor="e", font=NUMBER_FONT,
        )
        self.step_label.pack(side="left", padx=(6, 0))

        readout_row = tk.Frame(footer, bg=BACKGROUND)
        readout_row.pack(fill="x", pady=(6, 0))
        self.readout = tk.Label(readout_row, bg=BACKGROUND, fg=MUTED, font=NUMBER_FONT)
        self.readout.pack(side="left")
        ttk.Sizegrip(readout_row, style="Lab.TSizegrip").pack(side="right", anchor="se")

    def build_plots(self, parent):
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure
        from matplotlib.ticker import MultipleLocator, PercentFormatter, StrMethodFormatter

        figure = Figure(figsize=(7, 4), dpi=100, facecolor=BACKGROUND)
        figure.subplots_adjust(left=0.10, right=0.95, top=0.88, bottom=0.15, hspace=0.44)
        self.path_axis, below_axis = figure.subplots(2, 1, sharex=True, height_ratios=(2, 1))

        for axis in (self.path_axis, below_axis):
            axis.set_facecolor(BACKGROUND)
            axis.tick_params(colors=MUTED, labelsize=9, length=0, pad=5)
            axis.grid(axis="y", color=RULE, linewidth=0.65)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
            for name in ("left", "bottom"):
                axis.spines[name].set_color(RULE)

        self.path_axis.set_title(
            f"Position ({SAMPLE_COUNT} of {PATH_COUNT:,} walks)",
            loc="left", color=TEXT, fontsize=11, pad=8,
        )
        self.path_axis.axhline(0, color=MUTED, linewidth=0.8, alpha=0.65)
        self.path_lines = self.path_axis.plot(
            [], snoopy.empty((0, SAMPLE_COUNT)), color=PATH, alpha=0.5, linewidth=0.8,
        )
        self.expected_line, = self.path_axis.plot([], [], color=GOLD, linewidth=1.6, label="Expected position")
        self.path_axis.legend(
            loc="lower right", bbox_to_anchor=(1, 1.01), borderaxespad=0,
            frameon=False, labelcolor=MUTED, fontsize=9,
        )

        below_axis.set_title("Walks below their starting point", loc="left", color=TEXT, fontsize=11, pad=7)
        below_axis.set_xlabel("Step", color=MUTED, fontsize=9)
        below_axis.set_xlim(0, STEP_COUNT)
        below_axis.set_ylim(-0.035, 1.035)
        below_axis.set_yticks([0, 0.5, 1])
        below_axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        below_axis.xaxis.set_major_locator(MultipleLocator(1000))
        below_axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        self.below_line, = below_axis.plot([], [], color=TEXT, linewidth=1.2)
        self.below_marker, = below_axis.plot([], [], marker="o", markersize=4, color=GOLD, linestyle="none")
        self.playheads = [
            axis.axvline(STEP_COUNT, color=GOLD, alpha=0.7, linestyle=":", linewidth=1)
            for axis in (self.path_axis, below_axis)
        ]

        self.canvas = FigureCanvasTkAgg(figure, master=parent)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.plot_artists = (
            (self.path_axis, (*self.path_lines, self.expected_line, self.playheads[0])),
            (below_axis, (self.below_line, self.below_marker, self.playheads[1])),
        )
        for _, artists in self.plot_artists:
            for artist in artists:
                artist.set_animated(True)
        self.chart_backgrounds = []
        self.canvas.mpl_connect("draw_event", self.cache_chart_backgrounds)
        self.canvas.mpl_connect("resize_event", self.invalidate_chart_backgrounds)
        self.canvas.mpl_connect("button_press_event", self.seek_chart)

    def invalidate_chart_backgrounds(self, _event=None):
        self.chart_backgrounds.clear()

    def cache_chart_backgrounds(self, _event):
        # Matplotlib draws the axes here. Playback only repaints the moving lines.
        self.chart_backgrounds = [
            self.canvas.copy_from_bbox(axis.bbox) for axis, _ in self.plot_artists
        ]
        self.draw_chart_lines(update_screen=False)

    def draw_chart_lines(self, *, update_screen=True):
        if not self.chart_backgrounds:
            self.canvas.draw_idle()
            return
        for (axis, artists), background in zip(self.plot_artists, self.chart_backgrounds):
            self.canvas.restore_region(background)
            for artist in artists:
                axis.draw_artist(artist)
            if update_screen:
                self.canvas.blit(axis.bbox)

    def update_probability_labels(self):
        probability = self.probability.get()
        self.chance_label.config(text=f"{probability:.2%}")
        self.step_note.config(
            text=f"{1 - probability:.2%} chance of -1.  Expected change per step is 2p - 1.",
        )
        for preset, button in self.presets:
            button.state(["selected" if abs(preset - probability) < 1e-10 else "!selected"])

    def probability_changed(self, *_):
        self.update_probability_labels()
        if self.simulation_job is None:
            self.simulation_job = self.root.after(55, self.run_simulation)

    def run_simulation(self):
        self.simulation_job = None
        probability = self.probability.get()
        self.paths, self.below, self.mean_change = simulate_walks(self.draws, probability)
        self.drift = 2 * probability - 1
        self.expected = self.steps * self.drift
        # Keep the vertical scale steady as playback reveals the path.
        bottom = min(self.paths.min(), self.expected.min())
        top = max(self.paths.max(), self.expected.max())
        margin = max((top - bottom) * 0.08, 2)
        self.path_axis.set_ylim(bottom - margin, top + margin)
        self.invalidate_chart_backgrounds()
        self.show_step(self.current_step)

    def new_sample(self):
        self.pause()
        if self.simulation_job is not None:
            self.root.after_cancel(self.simulation_job)
        self.draws = self.rng.random((PATH_COUNT, STEP_COUNT))
        self.run_simulation()
        self.show_step(0)
        self.toggle_playback()

    def show_step(self, step):
        self.current_step = step
        self.timeline.set(step)
        end = step + 1
        visible_steps = self.steps[:end]
        for line, path in zip(self.path_lines, self.paths):
            line.set_data(visible_steps, path[:end])
        self.expected_line.set_data(visible_steps, self.expected[:end])
        self.below_line.set_data(visible_steps, self.below[:end])
        self.below_marker.set_data([step], [self.below[step]])
        for playhead in self.playheads:
            playhead.set_xdata([step, step])
        self.readout.config(text=(
            f"Expected / step {self.drift:+.4f}   "
            f"Mean change {self.mean_change[step]:+7,.1f}   "
            f"Below start {self.below[step]:6.1%}"
        ))
        self.step_label.config(text=f"{step:,} / {STEP_COUNT:,}")
        self.draw_chart_lines()

    def seek(self, value):
        self.pause()
        self.show_step(round(float(value)))
        self.play_button.config(text="Replay" if self.current_step == STEP_COUNT else "Play")

    def seek_chart(self, event):
        if event.inaxes is not None and event.xdata is not None and event.button == 1:
            self.seek(max(0, min(STEP_COUNT, event.xdata)))

    def toggle_playback(self):
        if self.playback_job is not None:
            self.pause()
            return
        if self.current_step == STEP_COUNT:
            self.show_step(0)
        self.play_button.config(text="Pause")
        self.playback_start = monotonic() - PLAYBACK_SECONDS * self.current_step / STEP_COUNT
        self.advance_playback()

    def advance_playback(self):
        # Tie progress to elapsed time so a slow frame doesn't stall the simulation.
        self.playback_job = None
        elapsed = monotonic() - self.playback_start
        step = min(round(elapsed * STEP_COUNT / PLAYBACK_SECONDS), STEP_COUNT)
        self.show_step(step)
        if step < STEP_COUNT:
            self.playback_job = self.root.after(40, self.advance_playback)
        else:
            self.play_button.config(text="Replay")

    def pause(self):
        if self.playback_job is not None:
            self.root.after_cancel(self.playback_job)
            self.playback_job = None
            self.play_button.config(text="Play")


def probability_explorer():
    root = open_tk_window()
    DriftLab(root)
    root.mainloop()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Drift Lab random walk simulator.")
    parser.add_argument("--console", action="store_true", help="Print the original simulation results.")
    if parser.parse_args().console:
        expectedvalue()
        coinflips()
    else:
        probability_explorer()
