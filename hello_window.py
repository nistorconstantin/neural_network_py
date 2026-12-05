import math
import tkinter as tk
from tkinter import ttk

try:
    from .canvas_views import LossPlotView, NetworkDiagramView, NodeTooltip
    from .neural_network import NeuralNetwork
except ImportError:
    from canvas_views import LossPlotView, NetworkDiagramView, NodeTooltip
    from neural_network import NeuralNetwork

Dataset = list[tuple[list[float], list[float]]]
DEFAULT_LEARNING_RATES: list[str] = ["0.01", "0.05", "0.1", "0.25", "0.5", "1.0"]


class HelloWindow:
    def __init__(
        self,
        nn: NeuralNetwork,
        losses: list[float],
        dataset: Dataset,
        on_train=None,
        on_train_chunk=None,
        total_epochs: int = 30000,
        chunk_size: int = 250,
        on_reset=None,
        function_names: list[str] | None = None,
        on_select_function=None,
        activation_names: list[str] | None = None,
        on_select_activation=None,
        loss_names: list[str] | None = None,
        on_select_loss=None,
        learning_rate: float = 0.5,
        learning_rate_presets: list[str] | None = None,
        on_select_learning_rate=None,
        title: str = "XOR Neural Network",
        width: int = 1040,
        height: int = 740,
    ) -> None:
        self.title = title
        self.__width = width
        self.__height = height
        self._last_size = (width, height)
        self.window: tk.Toplevel | tk.Tk | None = None
        self.output_text: tk.Text | None = None
        self.sample_combo: ttk.Combobox | None = None
        self.function_combo: ttk.Combobox | None = None
        self.activation_combo: ttk.Combobox | None = None
        self.loss_combo: ttk.Combobox | None = None
        self.lr_combo: ttk.Combobox | None = None
        self.train_btn: tk.Button | None = None
        self._tooltip: NodeTooltip | None = None
        self._diagram_view: NetworkDiagramView | None = None
        self._loss_view: LossPlotView | None = None
        self._sample_labels: list[str] = []
        self._summary_lines: list[tuple[str, str | None]] = []
        self.nn = nn
        self._losses = list(losses)
        self._dataset = dataset
        self._on_train = on_train
        self._on_train_chunk = on_train_chunk
        self._total_epochs = max(1, int(total_epochs))
        self._chunk_size = max(1, int(chunk_size))
        self._on_reset = on_reset
        self._function_names = function_names or []
        self._on_select_function = on_select_function
        self._activation_names = activation_names or []
        self._on_select_activation = on_select_activation
        self._loss_names = loss_names or []
        self._on_select_loss = on_select_loss
        self._learning_rate = float(learning_rate)
        self._learning_rate_presets = list(learning_rate_presets or DEFAULT_LEARNING_RATES)
        self._on_select_learning_rate = on_select_learning_rate
        self._selected_function_name: str = (
            self._function_names[0] if self._function_names else "XOR"
        )
        self._selected_activation_name: str = (
            self._activation_names[0] if self._activation_names else "Sigmoid"
        )
        self._selected_loss_name: str = (
            self._loss_names[0] if self._loss_names else "MSE"
        )
        self._is_training_live = False
        self._train_after_id: str | None = None

    @property
    def geometry(self) -> str:
        return f"{self.__width}x{self.__height}"

    def set_dimensions(self, width: int, height: int) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("Width and height must be positive integers.")
        self.__width = width
        self.__height = height
        self._last_size = (width, height)
        if self.window is not None and self.window.winfo_exists():
            self.window.geometry(self.geometry)

    def _build_sample_labels(self) -> list[str]:
        return [
            f"[{', '.join(str(int(v)) for v in inputs)}] (target={int(expected[0])})"
            for inputs, expected in self._dataset
        ]

    def show(self) -> None:
        if self.window is not None and self.window.winfo_exists():
            self.window.lift()
            self.window.focus_force()
            return

        win = tk.Tk() if tk._default_root is None else tk.Toplevel()
        win.title(self.title)
        win.geometry(self.geometry)
        win.protocol("WM_DELETE_WINDOW", self._on_close)
        win.bind("<Configure>", self._on_configure)

        controls = tk.Frame(win)
        controls.pack(pady=(12, 8), padx=12, fill="x")

        train_btn = tk.Button(
            controls,
            text=f"Train {self._selected_function_name}",
            command=self._handle_train_click,
        )
        train_btn.pack(side="left")
        self.train_btn = train_btn

        reset_btn = tk.Button(controls, text="Reset", command=self._handle_reset_click)
        reset_btn.pack(side="left", padx=(8, 0))

        if self._function_names and self._on_select_function is not None:
            tk.Label(controls, text="Function:").pack(side="left", padx=(10, 4))
            func_combo = ttk.Combobox(
                controls,
                values=self._function_names,
                state="readonly",
                width=19,
            )
            func_combo.current(0)
            func_combo.bind("<<ComboboxSelected>>", lambda _event: self._on_function_selected())
            func_combo.pack(side="left")
            self.function_combo = func_combo

        if self._activation_names and self._on_select_activation is not None:
            tk.Label(controls, text="Activation:").pack(side="left", padx=(10, 4))
            act_combo = ttk.Combobox(
                controls,
                values=self._activation_names,
                state="readonly",
                width=10,
            )
            act_combo.current(0)
            act_combo.bind("<<ComboboxSelected>>", lambda _event: self._on_activation_selected())
            act_combo.pack(side="left")
            self.activation_combo = act_combo

        if self._loss_names and self._on_select_loss is not None:
            tk.Label(controls, text="Loss:").pack(side="left", padx=(10, 4))
            loss_combo = ttk.Combobox(
                controls,
                values=self._loss_names,
                state="readonly",
                width=7,
            )
            loss_combo.current(0)
            loss_combo.bind("<<ComboboxSelected>>", lambda _event: self._on_loss_selected())
            loss_combo.pack(side="left")
            self.loss_combo = loss_combo

        if self._on_select_learning_rate is not None:
            tk.Label(controls, text="LR:").pack(side="left", padx=(10, 4))
            lr_combo = ttk.Combobox(
                controls,
                values=self._learning_rate_presets,
                state="normal",
                width=7,
            )
            lr_combo.set(f"{self._learning_rate:g}")
            lr_combo.bind("<<ComboboxSelected>>", lambda _event: self._on_learning_rate_submitted())
            lr_combo.bind("<Return>", lambda _event: self._on_learning_rate_submitted())
            lr_combo.pack(side="left")
            self.lr_combo = lr_combo

        tk.Label(controls, text="Inspect Input:").pack(side="left", padx=(10, 4))

        self._sample_labels = self._build_sample_labels()
        combo = ttk.Combobox(
            controls,
            values=self._sample_labels,
            state="readonly",
            width=22,
        )
        if self._sample_labels:
            combo.current(0)
        combo.bind("<<ComboboxSelected>>", lambda _event: self._on_input_selected())
        combo.pack(side="left")
        self.sample_combo = combo

        self._tooltip = NodeTooltip(win)

        network_canvas = tk.Canvas(
            win,
            height=220,
            bg="#f8fafc",
            highlightthickness=1,
            highlightbackground="#cbd5e1",
        )
        network_canvas.pack(padx=12, pady=(0, 8), fill="x")
        self._diagram_view = NetworkDiagramView(network_canvas, self._tooltip)
        network_canvas.bind("<Configure>", lambda _event: self._render_diagram())

        loss_canvas = tk.Canvas(
            win,
            height=135,
            bg="#ffffff",
            highlightthickness=1,
            highlightbackground="#cbd5e1",
        )
        loss_canvas.pack(padx=12, pady=(0, 8), fill="x")
        self._loss_view = LossPlotView(loss_canvas)
        loss_canvas.bind("<Configure>", lambda _event: self._render_loss())

        text_frame = tk.Frame(win)
        text_frame.pack(padx=12, pady=(0, 12), fill="both", expand=True)

        scrollbar = tk.Scrollbar(text_frame)
        scrollbar.pack(side="right", fill="y")

        text_widget = tk.Text(
            text_frame,
            font=("Courier", 10),
            height=11,
            width=84,
            state="disabled",
            yscrollcommand=scrollbar.set,
        )
        text_widget.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=text_widget.yview)

        text_widget.tag_configure("fire_high", foreground="#1b7a2b", font=("Courier", 10, "bold"))
        text_widget.tag_configure("fire_mid", foreground="#9a6700")
        text_widget.tag_configure("fire_low", foreground="#6e7781")
        self.output_text = text_widget

        self._refresh_all()
        self._last_size = (self.__width, self.__height)
        self.window = win

    def _sync_train_button_state(self) -> None:
        if self.train_btn is None or not self.train_btn.winfo_exists():
            return
        if self._is_training_live:
            self.train_btn.config(text="Stop Training")
        else:
            self.train_btn.config(text=f"Train {self._selected_function_name}")

    def _cancel_live_training(self) -> None:
        self._is_training_live = False
        if (
            self._train_after_id is not None
            and self.window is not None
            and self.window.winfo_exists()
        ):
            try:
                self.window.after_cancel(self._train_after_id)
            except tk.TclError:
                pass
        self._train_after_id = None
        self._sync_train_button_state()

    def _schedule_next_train_chunk(self, chunk_index: int) -> None:
        if not self._is_training_live or self.window is None or not self.window.winfo_exists():
            return
        self._train_after_id = self.window.after(
            10,
            lambda idx=chunk_index: self._run_train_chunk(idx),
        )

    def _run_train_chunk(self, chunk_index: int) -> None:
        self._train_after_id = None
        if not self._is_training_live or self.window is None or not self.window.winfo_exists():
            return

        remaining = self._total_epochs - len(self._losses)
        if remaining <= 0 or self._on_train_chunk is None:
            self._is_training_live = False
            self._sync_train_button_state()
            self._refresh_all()
            return

        step_size = min(self._chunk_size, remaining)
        new_losses = self._on_train_chunk(step_size)
        self._losses.extend(new_losses)

        if len(self._losses) >= self._total_epochs:
            self._is_training_live = False
            self._sync_train_button_state()
            self._refresh_all()
            return

        self._render_loss()
        self._render_diagram()
        if chunk_index % 4 == 0:
            self._update_summary_lines()
            self._render_text_lines(self._build_display_lines())

        self._schedule_next_train_chunk(chunk_index + 1)

    def _selected_sample_index(self) -> int:
        if not self._dataset:
            return 0
        if self.sample_combo is not None:
            idx = self.sample_combo.current()
            if 0 <= idx < len(self._dataset):
                return idx
        return 0

    def _handle_train_click(self) -> None:
        if self._tooltip:
            self._tooltip.hide()

        if self._is_training_live:
            self._cancel_live_training()
            self._refresh_all()
            return

        if self._on_train_chunk is not None:
            self._losses = []
            self._is_training_live = True
            self._sync_train_button_state()
            self._schedule_next_train_chunk(chunk_index=0)
            return

        if self._on_train is not None:
            self._losses = self._on_train()
        self._refresh_all()

    def _handle_reset_click(self) -> None:
        self._cancel_live_training()
        if self._tooltip:
            self._tooltip.hide()
        if self._on_reset is not None:
            self.nn, self._losses = self._on_reset()
        self._refresh_all()

    def _on_function_selected(self) -> None:
        if self.function_combo is None or self._on_select_function is None:
            return
        chosen_name = self.function_combo.get()
        if not chosen_name:
            return

        self._cancel_live_training()
        self._selected_function_name = chosen_name
        self._sync_train_button_state()

        prev_idx = self._selected_sample_index()
        if self._tooltip:
            self._tooltip.hide()
        self.nn, self._losses, self._dataset = self._on_select_function(chosen_name)

        self._sample_labels = self._build_sample_labels()
        if self.sample_combo is not None:
            self.sample_combo["values"] = self._sample_labels
            if self._sample_labels:
                self.sample_combo.current(min(prev_idx, len(self._sample_labels) - 1))

        self._refresh_all()

    def _on_activation_selected(self) -> None:
        if self.activation_combo is None or self._on_select_activation is None:
            return
        chosen_name = self.activation_combo.get()
        if not chosen_name:
            return

        self._cancel_live_training()
        self._selected_activation_name = chosen_name
        if self._tooltip:
            self._tooltip.hide()
        self.nn, self._losses = self._on_select_activation(chosen_name)
        self._refresh_all()

    def _on_loss_selected(self) -> None:
        if self.loss_combo is None or self._on_select_loss is None:
            return
        chosen_name = self.loss_combo.get()
        if not chosen_name:
            return

        self._cancel_live_training()
        self._selected_loss_name = chosen_name
        if self._tooltip:
            self._tooltip.hide()
        self.nn, self._losses = self._on_select_loss(chosen_name)
        self._refresh_all()

    def _on_learning_rate_submitted(self) -> None:
        if self.lr_combo is None or self._on_select_learning_rate is None:
            return
        raw_val = self.lr_combo.get().strip()
        try:
            parsed_lr = float(raw_val)
            if math.isnan(parsed_lr) or math.isinf(parsed_lr) or parsed_lr <= 0.0:
                raise ValueError("Learning rate must be positive.")
        except ValueError:
            self.lr_combo.set(f"{self._learning_rate:g}")
            return

        self._cancel_live_training()
        self._learning_rate = parsed_lr
        self.lr_combo.set(f"{self._learning_rate:g}")
        if self._tooltip:
            self._tooltip.hide()
        self.nn, self._losses = self._on_select_learning_rate(self._learning_rate)
        self._refresh_all()

    def _on_input_selected(self) -> None:
        if self._tooltip:
            self._tooltip.hide()
        self._render_text_lines(self._build_display_lines())
        self._render_diagram()

    @staticmethod
    def _firing_tag(firing: float) -> str:
        if firing >= 0.7:
            return "fire_high"
        if firing >= 0.3:
            return "fire_mid"
        return "fire_low"

    def _build_display_lines(self) -> list[tuple[str, str | None]]:
        lines: list[tuple[str, str | None]] = list(self._summary_lines)
        if not self._dataset:
            return lines

        chosen_inputs, chosen_target = self._dataset[self._selected_sample_index()]
        final_pred = self.nn.predict(chosen_inputs)[0]
        chosen_fmt = ", ".join(str(int(v)) for v in chosen_inputs)

        lines.append(("-" * 72, None))
        lines.append(
            (
                f"Neuron Firing for Input [{chosen_fmt}] (Target: {int(chosen_target[0])}, Pred: {final_pred:.4f}):",
                None,
            )
        )

        prev_activations = list(chosen_inputs)
        for layer_idx, layer in enumerate(self.nn.layers, start=1):
            lines.append((f"  Layer {layer_idx} ({len(layer.neurons)} neurons):", None))
            next_activations: list[float] = []
            for neuron_idx, neuron in enumerate(layer.neurons, start=1):
                z = neuron.bias + sum(w * x for w, x in zip(neuron.weights, prev_activations))
                firing = neuron.last_output
                next_activations.append(firing)

                bar_len = max(0, min(10, math.floor(firing * 10 + 0.5)))
                meter = "#" * bar_len + "-" * (10 - bar_len)
                w_fmt = ", ".join(f"{w:+.2f}" for w in neuron.weights)

                line_text = (
                    f"    N{neuron_idx}: fire={firing:.3f} [{meter}] z={z:+.2f} b={neuron.bias:+.2f} w=[{w_fmt}]"
                )
                lines.append((line_text, self._firing_tag(firing)))
            prev_activations = next_activations

        return lines

    def _render_text_lines(self, lines: list[tuple[str, str | None]]) -> None:
        if self.output_text is not None and self.output_text.winfo_exists():
            self.output_text.config(state="normal")
            self.output_text.delete("1.0", tk.END)
            for line_text, tag in lines:
                start_idx = self.output_text.index(tk.INSERT)
                self.output_text.insert(tk.END, line_text + "\n")
                if tag is not None:
                    end_idx = self.output_text.index(f"{start_idx} lineend")
                    self.output_text.tag_add(tag, start_idx, end_idx)
            self.output_text.config(state="disabled")

    def _render_diagram(self) -> None:
        if self._diagram_view is not None:
            self._diagram_view.render(self.nn, self._dataset, self._selected_sample_index())

    def _render_loss(self) -> None:
        if self._loss_view is not None:
            self._loss_view.render(self._losses, self._selected_function_name)

    def _update_summary_lines(self) -> None:
        if self._losses:
            loss_line = (
                f"Loss Curve ({len(self._losses)}/{self._total_epochs} epochs): "
                f"{self._losses[0]:.4f} -> {self._losses[-1]:.6f}"
            )
        else:
            loss_line = f"Loss Curve (0/{self._total_epochs} epochs): waiting..."

        summary: list[tuple[str, str | None]] = [
            (
                f"Function: {self._selected_function_name} | "
                f"Activation: {self._selected_activation_name} | "
                f"Loss: {self._selected_loss_name} | "
                f"LR: {self._learning_rate:g}",
                None,
            ),
            (loss_line, None),
            ("-" * 72, None),
            (f"All {self._selected_function_name} Predictions:", None),
        ]
        for inputs, expected in self._dataset:
            raw_pred = self.nn.predict(inputs)[0]
            rounded = round(raw_pred)
            in_fmt = ", ".join(str(int(v)) for v in inputs)
            summary.append(
                (
                    f"  [{in_fmt}] -> Target: {int(expected[0])} | Raw: {raw_pred:.4f} | Pred: {rounded}",
                    None,
                )
            )
        self._summary_lines = summary

    def _refresh_all(self) -> None:
        self._update_summary_lines()
        self._render_text_lines(self._build_display_lines())
        self._render_diagram()
        self._render_loss()

    def _on_configure(self, event: tk.Event) -> None:
        if self.window is None or event.widget is not self.window:
            return
        new_size = (event.width, event.height)
        if new_size != self._last_size and event.width > 1 and event.height > 1:
            self.__width = event.width
            self.__height = event.height
            self._last_size = new_size

    def _on_close(self) -> None:
        self._cancel_live_training()
        if self._tooltip is not None:
            self._tooltip.destroy()
            self._tooltip = None
        self._diagram_view = None
        self._loss_view = None
        if self.window is not None:
            self.window.destroy()
            self.window = None
            self.output_text = None
            self.sample_combo = None
            self.function_combo = None
            self.activation_combo = None
            self.loss_combo = None
            self.lr_combo = None
            self.train_btn = None